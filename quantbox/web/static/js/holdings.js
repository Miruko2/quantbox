/* ---------- 我的持仓 ---------- */
async function loadHoldings() {
  let d;
  try { d = await api("/api/holdings"); }
  catch (e) { $("#hd-table").innerHTML = `<div class="empty">加载失败: ${esc(e.message)}</div>`; return; }
  const items = d.holdings || [];
  // 跌破止损提醒
  const broken = d.broken_stops || 0;
  const alertEl = $("#hd-broken-alert");
  if (broken > 0) {
    alertEl.style.display = "inline-block";
    alertEl.textContent = `⚠ ${broken} 只持仓已跌破止损价!`;
  } else { alertEl.style.display = "none"; }

  if (!items.length) {
    $("#hd-table").innerHTML = `<div class="empty">暂无持仓, 点"+ 添加持仓"记录你的买入</div>`;
    return;
  }
  $("#hd-table").innerHTML = `<table><tr>
    <th class="left">代码</th><th class="left">名称</th><th>买入价</th><th>现价</th>
    <th>数量</th><th>市值</th><th>浮盈</th><th>浮盈%</th>
    <th>止损价</th><th>距止损</th><th>持有天数</th><th>操作</th></tr>` +
    items.map(h => {
      const px = h.current_price;
      const stop = h.stop_price;
      let distStyle = "var(--muted)", distTxt = "-";
      if (px && stop) {
        const dist = h.dist_to_stop;
        if (px <= stop) { distStyle = "#f85149"; distTxt = "已跌破!"; }
        else if (dist < 0.02) { distStyle = "#d29922"; distTxt = pct(dist); }
        else { distStyle = "var(--pos)"; distTxt = pct(dist); }
      }
      return `<tr>
        <td class="left">${symCell(h.symbol, "ashare")}</td>
        <td class="left">${esc(h.name||"-")}</td>
        <td>${fmt(h.buy_price)}</td>
        <td>${px!=null?fmt(px):'-'}</td>
        <td>${fmt(h.qty,0)}</td>
        <td>${h.value!=null?fmt(h.value,0):'-'}</td>
        <td class="${cls(h.upnl)}">${h.upnl!=null?fmt(h.upnl):'-'}</td>
        <td class="${cls(h.upnl_pct)}">${h.upnl_pct!=null?pct(h.upnl_pct):'-'}</td>
        <td>${stop?fmt(stop):'-'}</td>
        <td style="color:${distStyle}">${distTxt}</td>
        <td>${h.hold_days!=null?h.hold_days+'天':'-'}</td>
        <td><button class="btn ghost" style="padding:2px 8px;font-size:11px" onclick="delHolding('${esc(h.symbol)}','${esc(h.buy_date||"")}')">删除</button></td>
      </tr>`;
    }).join("") + "</table>";
}
async function delHolding(symbol, buy_date) {
  if (!confirm(`删除 ${symbol} 的持仓?`)) return;
  try {
    await fetch("/api/holdings", {method:"DELETE", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({symbol, buy_date})});
    loadHoldings();
  } catch (e) { alert("删除失败: " + e.message); }
}
// 添加持仓表单
$("#hd-add-btn").onclick = () => {
  const today = new Date().toISOString().slice(0,10);
  $("#hd-date").value = today;
  $("#hd-form").style.display = "block";
};
$("#hd-cancel").onclick = () => { $("#hd-form").style.display = "none"; };
$("#hd-save").onclick = async () => {
  const body = {
    symbol: $("#hd-symbol").value.trim(),
    name: $("#hd-name").value.trim(),
    buy_price: parseFloat($("#hd-price").value),
    qty: parseFloat($("#hd-qty").value),
    buy_date: $("#hd-date").value,
    stop_price: parseFloat($("#hd-stop").value) || null,
    note: $("#hd-note").value.trim(),
  };
  if (!body.symbol || !body.buy_price || !body.qty) { alert("代码/买入价/数量必填"); return; }
  try {
    const r = await fetch("/api/holdings", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
    if (!r.ok) { const e = await r.json().catch(()=>({})); throw new Error(e.detail || r.statusText); }
    $("#hd-form").style.display = "none";
    ["#hd-symbol","#hd-name","#hd-price","#hd-qty","#hd-stop","#hd-note"].forEach(s => $(s).value = "");
    loadHoldings();
  } catch (e) { alert("保存失败: " + e.message); }
};
loaders.holdings = loadHoldings;
