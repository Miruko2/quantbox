/* ---------- 账户总览 ---------- */
async function loadOverview() {
  const s = await api("/api/summary");
  const isFut = s.mode === "futures";
  const items = [
    [isFut ? `总权益 (期货 ${s.leverage}x)` : "总权益 (USDT)", fmt(s.equity), ""],
    ["可用现金", fmt(s.cash), ""],
    [isFut ? "保证金+浮盈" : "持仓市值", fmt(s.market_value), ""],
    ["浮动盈亏", fmt(s.unrealized_pnl), cls(s.unrealized_pnl)],
    ["已实现盈亏", fmt(s.realized_pnl), cls(s.realized_pnl)],
    ["累计手续费", fmt(s.total_commission), ""],
    ["成交笔数", s.trade_count, ""],
  ];
  if (isFut) {
    items.push(["累计资金费", fmt(s.total_funding), ""]);
    items.push(["强平次数", s.liquidations, s.liquidations > 0 ? "neg" : ""]);
  }
  $("#ov-cards").innerHTML = items.map(([l,v,c]) =>
    `<div class="card"><div class="label">${l}</div><div class="value ${c}">${v}</div></div>`).join("");

  if (s.positions.length && isFut) {
    $("#ov-positions").innerHTML = `<table><tr>
      <th class="left">标的</th><th class="left">方向</th><th>数量</th><th>开仓价</th><th>现价</th>
      <th>名义价值</th><th>保证金</th><th>浮盈</th><th>浮盈%(对保证金)</th></tr>` +
      s.positions.map(p => `<tr>
        <td class="left">${symCell(p.symbol, s.market || "crypto")}</td>
        <td class="left"><span class="tag ${p.side === "long" ? "buy" : "sell"}">${p.side === "long" ? "多" : "空"}</span></td>
        <td>${fmt(p.qty,6)}</td><td>${fmt(p.avg_cost,4)}</td><td>${fmt(p.price,4)}</td>
        <td>${fmt(p.notional)}</td><td>${fmt(p.margin)}</td>
        <td class="${cls(p.upnl)}">${fmt(p.upnl)}</td><td class="${cls(p.upnl)}">${pct(p.upnl_pct)}</td></tr>`).join("") + "</table>";
  } else if (s.positions.length) {
    $("#ov-positions").innerHTML = `<table><tr>
      <th class="left">标的</th><th>数量</th><th>成本价</th><th>现价</th><th>市值</th><th>浮盈</th><th>浮盈%</th></tr>` +
      s.positions.map(p => `<tr>
        <td class="left">${symCell(p.symbol, s.market || "crypto")}</td><td>${fmt(p.qty,6)}</td><td>${fmt(p.avg_cost,4)}</td>
        <td>${fmt(p.price,4)}</td><td>${fmt(p.value)}</td>
        <td class="${cls(p.upnl)}">${fmt(p.upnl)}</td><td class="${cls(p.upnl)}">${pct(p.upnl_pct)}</td></tr>`).join("") + "</table>";
  } else {
    $("#ov-positions").innerHTML = `<div class="empty">暂无持仓${isFut ? "（donchian突破策略空仓等待是常态）" : ""}</div>`;
  }

  const eq = await api("/api/equity");
  const c = chart("ov-equity");
  if (!eq.length) { c.clear(); c.setOption({title:{text:"暂无快照数据(模拟盘每轮记录一次)",left:"center",top:"middle",textStyle:{color:"#8b949e",fontSize:13}}}); return; }
  c.setOption({
    grid: GRID, tooltip: {trigger:"axis"},
    xAxis: {type:"category", data: eq.map(r=>r.ts.slice(5,16).replace("T"," ")), ...AXIS},
    yAxis: {type:"value", scale:true, ...AXIS},
    series: [{name:"权益", type:"line", data: eq.map(r=>r.equity.toFixed(2)), showSymbol:false, lineStyle:{color:"#58a6ff",width:2}, areaStyle:{color:"rgba(88,166,255,.08)"}}],
  }, true);
}
loaders.overview = loadOverview;
