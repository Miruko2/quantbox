/* ---------- 行情图表 ---------- */
const chState = {market:"crypto", symbol:"", tf:"15m", symbols:{crypto:[],ashare:[]}};
// 全局跳转: 任何页面点股票代码 → 切到行情图表页并加载该股票K线
// market 推断: 6位数字/SH/SZ 开头 → ashare, 否则 crypto(含/的视为交易对)
function gotoChart(symbol, market) {
  if (!symbol) return;
  if (!market) market = /^[0-9]{6}$|^sh|^sz/i.test(symbol) ? "ashare" : "crypto";
  // 切到「行情」组的图表子页(新两级导航)
  _curGroup = "market";
  document.querySelectorAll("#nav button").forEach(b => b.classList.toggle("active", b.dataset.group === "market"));
  _renderSubnav("market");
  document.querySelectorAll("#subnav button").forEach(b => b.classList.toggle("on", b.dataset.page === "chart"));
  _showPage("chart");
  // 同步 ch-market 按钮高亮
  document.querySelectorAll("#ch-market button").forEach(b => b.classList.toggle("on", b.dataset.v === market));
  document.getElementById("ch-tf").style.visibility = market === "crypto" ? "visible" : "hidden";
  // 设置 symbol 并触发加载
  chState.market = market;
  chState.symbol = symbol;
  // 同步 select 显示(若该 symbol 在列表里)
  const sel = $("#ch-symbol");
  if (sel) sel.value = symbol;
  loadKline();
  // 图表 resize(切页后画布需重新计算尺寸)
  setTimeout(() => { const c = charts["ch-kline"]; if (c) c.resize(); }, 50);
  window.scrollTo({top:0, behavior:"smooth"});
}
// 生成可点击的股票代码单元格(全局复用)
function symCell(symbol, market) {
  // A股代码(6位数字)弹出个股详情抽屉(D3); crypto 仍跳行情图表页
  const isAShare = /^[0-9]{6}$/.test(symbol);
  if (isAShare) {
    return `<a href="javascript:openStockDrawer('${esc(symbol)}')" style="color:var(--blue);text-decoration:none">${esc(symbol)}</a>`;
  }
  return `<a href="javascript:gotoChart('${esc(symbol)}','${market||""}')" style="color:var(--blue);text-decoration:none">${esc(symbol)}</a>`;
}

// 通用分段按钮绑定(写 chState[key])
function segBind(id, key, cb) {
  document.getElementById(id).addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    document.querySelectorAll(`#${id} button`).forEach(x => x.classList.toggle("on", x===b));
    chState[key] = b.dataset.v; cb();
  });
}
segBind("ch-market","market", () => { fillSymbols(); loadKline(); });
segBind("ch-tf","tf", loadKline);
$("#ch-symbol").addEventListener("change", e => { chState.symbol = e.target.value; loadKline(); });

// 搜索框: 输入≥2字符防抖300ms调 search 接口, datalist 自动下拉; 选中后触发 loadKline
let _searchTimer = null;
$("#ch-search").addEventListener("input", () => {
  clearTimeout(_searchTimer);
  const q = $("#ch-search").value.trim();
  if (q.length < 2) { $("#ch-symbols-list").innerHTML = ""; return; }
  _searchTimer = setTimeout(async () => {
    try {
      const d = await api(`/api/symbols/search?market=${chState.market}&q=${encodeURIComponent(q)}`);
      $("#ch-symbols-list").innerHTML = (d.results||[]).map(r=>`<option value="${esc(r.symbol)}">${esc(r.name)} (${esc(r.symbol)})</option>`).join("");
    } catch (e) { /* 静默: 搜索失败不阻塞 */ }
  }, 300);
});
$("#ch-search").addEventListener("change", e => {
  const v = e.target.value.trim();
  if (!v) return;
  chState.symbol = v;
  $("#ch-symbol").value = v;  // 同步 select 显示(若列表里有)
  loadKline();
});

function fillSymbols() {
  const list = chState.symbols[chState.market] || [];
  $("#ch-symbol").innerHTML = list.map(s=>`<option>${esc(s)}</option>`).join("");
  chState.symbol = list[0] || "";
  document.getElementById("ch-tf").style.visibility = chState.market==="crypto" ? "visible" : "hidden";
}
async function loadChartPage() {
  chState.symbols = await api("/api/symbols");
  if (!chState.symbol) fillSymbols();
  loadKline();
}
async function loadKline() {
  if (!chState.symbol) return;
  const tf = chState.market==="crypto" ? chState.tf : "1d";
  const c = chart("ch-kline");
  c.showLoading({textColor:"#8b949e", maskColor:"rgba(13,17,23,.6)"});
  try {
    const d = await api(`/api/kline?market=${chState.market}&symbol=${encodeURIComponent(chState.symbol)}&timeframe=${tf}`);
    c.hideLoading();
    const bars = d.bars;
    const dts = bars.map(b=>b.dt);
    const buys = [], sells = [];
    for (const f of d.fills) {
      const t = f.dt.slice(0,16).replace("T"," ");
      let idx = -1;
      for (let i=0;i<dts.length;i++) if (dts[i] <= t) idx = i; else break;
      if (idx >= 0) (f.side==="buy"?buys:sells).push({coord:[idx, f.price], value:f.side==="buy"?"B":"S"});
    }
    // 新鲜度提示: 显示"数据截至 {last_dt}", stale 时黄底警示
    const lastDt = d.last_dt;
    const stale = d.stale;
    if (lastDt) {
      const warn = stale ? ' ⚠ 数据未更新到最新交易日' : '';
      $("#ch-status").innerHTML = `数据截至 ${esc(lastDt)}${warn}`;
      $("#ch-status").style.color = stale ? "#d29922" : "var(--muted)";
    } else {
      $("#ch-status").textContent = "";
    }
    // A股叠加 MA20/MA60
    const closes = bars.map(b=>b.close);
    const seriesExtra = chState.market === "ashare" ? [
      {name:"MA20", type:"line", data: calcMA(closes, 20), showSymbol:false, lineStyle:{color:"#d29922",width:1}, smooth:true},
      {name:"MA60", type:"line", data: calcMA(closes, 60), showSymbol:false, lineStyle:{color:"#a371f7",width:1}, smooth:true},
    ] : [];
    c.setOption({
      animation: false,
      grid: [{left:70,right:20,top:20,height:"58%"},{left:70,right:20,top:"74%",height:"14%"}],
      axisPointer: {link:[{xAxisIndex:"all"}]},
      tooltip: {trigger:"axis", axisPointer:{type:"cross"}},
      xAxis: [
        {type:"category", data:dts, gridIndex:0, ...AXIS},
        {type:"category", data:dts, gridIndex:1, axisLabel:{show:false}, ...AXIS},
      ],
      yAxis: [
        {type:"value", scale:true, gridIndex:0, ...AXIS},
        {type:"value", gridIndex:1, axisLabel:{show:false}, splitLine:{show:false}},
      ],
      dataZoom: [
        {type:"inside", xAxisIndex:[0,1], start:60, end:100},
        {type:"slider", xAxisIndex:[0,1], bottom:0, height:18, borderColor:"#30363d", backgroundColor:"#161b22", fillerColor:"rgba(88,166,255,.15)", textStyle:{color:"#8b949e"}},
      ],
      series: [
        {
          name: chState.symbol, type:"candlestick",
          data: bars.map(b=>[b.open,b.close,b.low,b.high]),
          itemStyle: {color:"#3fb950", color0:"#f85149", borderColor:"#3fb950", borderColor0:"#f85149"},
          markPoint: {
            symbolSize: 26,
            data: [
              ...buys.map(p=>({...p, symbol:"pin", itemStyle:{color:"#3fb950"}, label:{color:"#fff",fontSize:10}})),
              ...sells.map(p=>({...p, symbol:"pin", symbolRotate:180, itemStyle:{color:"#f85149"}, label:{color:"#fff",fontSize:10,offset:[0,2]}})),
            ],
          },
        },
        ...seriesExtra,
        {
          name:"成交量", type:"bar", xAxisIndex:1, yAxisIndex:1,
          data: bars.map(b=>({value:b.volume, itemStyle:{color: b.close>=b.open ? "rgba(63,185,80,.5)" : "rgba(248,81,73,.5)"}})),
        },
      ],
    }, true);
  } catch (err) {
    c.hideLoading(); c.clear();
    c.setOption({title:{text:"加载失败: "+err.message, left:"center", top:"middle", textStyle:{color:"#f85149",fontSize:13}}});
  }
}
loaders.chart = loadChartPage;
