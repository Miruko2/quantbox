/* ---------- 回测报告 ---------- */
async function loadBacktest() {
  const list = await api("/api/backtests");
  const sel = $("#bt-select");
  if (!list.length) { $("#bt-cards").innerHTML=""; $("#bt-trades").innerHTML=`<div class="empty">暂无回测报告, 先运行: python -m quantbox.cli backtest</div>`; return; }
  sel.innerHTML = list.map(m=>`<option value="${esc(m.tag)}">${esc(m.tag)} (${esc(m.strategy)} / ${esc(m.market)})</option>`).join("");
  renderBacktest(sel.value);
  sel.onchange = () => renderBacktest(sel.value);
}
async function renderBacktest(tag) {
  const d = await api("/api/backtest/"+tag);
  const m = d.meta.metrics;
  const items = [
    ["总收益率", pct(m.total_return), cls(m.total_return)],
    ["年化收益", pct(m.cagr), cls(m.cagr)],
    ["最大回撤", pct(m.max_drawdown), "neg"],
    ["夏普比率", fmt(m.sharpe), ""],
    ["交易次数", m.num_trades, ""],
    ["胜率", pct(m.win_rate), ""],
  ];
  $("#bt-cards").innerHTML = items.map(([l,v,c]) =>
    `<div class="card"><div class="label">${l}</div><div class="value ${c}">${v}</div></div>`).join("");
  chart("bt-equity").setOption({
    grid: GRID, tooltip:{trigger:"axis"},
    xAxis:{type:"category", data:d.equity.map(r=>r.ts.slice(0,16)), ...AXIS},
    yAxis:{type:"value", scale:true, ...AXIS},
    series:[{type:"line", data:d.equity.map(r=>r.equity.toFixed(2)), showSymbol:false, lineStyle:{color:"#58a6ff",width:1.5}, areaStyle:{color:"rgba(88,166,255,.08)"}}],
  }, true);
  $("#bt-trades").innerHTML = d.trades.length ? `<table><tr>
    <th class="left">标的</th><th class="left">平仓时间</th><th>数量</th><th>成本</th><th>卖价</th><th>盈亏</th><th>盈亏%</th></tr>` +
    d.trades.map(t => `<tr>
      <td class="left">${symCell(t.symbol, "")}</td><td class="left">${esc((t.exit_dt||"").slice(0,16))}</td>
      <td>${fmt(t.qty,4)}</td><td>${fmt(t.avg_cost,4)}</td><td>${fmt(t.exit_price,4)}</td>
      <td class="${cls(+t.pnl)}">${fmt(t.pnl)}</td><td class="${cls(+t.pnl_pct)}">${pct(+t.pnl_pct)}</td></tr>`).join("") + "</table>"
    : `<div class="empty">无交易</div>`;
}
loaders.backtest = loadBacktest;
