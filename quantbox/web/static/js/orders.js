/* ---------- 订单/事件 ---------- */
let evKind = "";
// 简化版分段按钮绑定(不写 chState, 直接回调 value)
function segBindSimple(id, cb) {
  document.getElementById(id).addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    document.querySelectorAll(`#${id} button`).forEach(x => x.classList.toggle("on", x===b));
    cb(b.dataset.v);
  });
}
segBindSimple("od-kind", v => { evKind = v; loadOrders(); });
async function loadOrders() {
  const trades = await api("/api/trades");
  $("#od-trades").innerHTML = trades.length ? `<table><tr>
    <th class="left">时间(UTC)</th><th class="left">方向</th><th class="left">标的</th>
    <th>数量</th><th>价格</th><th>手续费</th><th class="left">备注</th></tr>` +
    trades.map(t => `<tr>
      <td class="left">${esc(t.dt.slice(0,19).replace("T"," "))}</td>
      <td class="left"><span class="tag ${t.side}">${t.side==="buy"?"买入":"卖出"}</span></td>
      <td class="left">${symCell(t.symbol, "")}</td><td>${fmt(t.qty,6)}</td><td>${fmt(t.price,4)}</td>
      <td>${fmt(t.commission,4)}</td><td class="left" style="color:var(--muted)">${esc(t.note)}</td></tr>`).join("") + "</table>"
    : `<div class="empty">暂无成交</div>`;

  const events = await api("/api/events?kind=" + evKind);
  $("#od-events").innerHTML = events.length ? `<table><tr>
    <th class="left">时间(UTC)</th><th class="left">类型</th><th class="left">内容</th></tr>` +
    events.map(ev => `<tr>
      <td class="left" style="white-space:nowrap">${esc(ev.ts.slice(0,19).replace("T"," "))}</td>
      <td class="left"><span class="tag ${esc(ev.kind)}">${esc(ev.kind)}</span></td>
      <td class="left">${esc(ev.message)}</td></tr>`).join("") + "</table>"
    : `<div class="empty">暂无事件</div>`;
}
loaders.orders = loadOrders;
