/* ---------- OKX Demo 状态 (C0-B) ---------- */
async function loadPerp() {
  let s;
  try {
    s = await api("/api/perp-demo-status");
  } catch (e) {
    $("#perp-cards").innerHTML = `<div class="empty">状态查询失败: ${esc(e.message)}</div>`;
    $("#perp-detail").innerHTML = "";
    return;
  }

  // 查询失败 -> 只显示错误，不伪造空仓
  if (!s.ok) {
    $("#perp-cards").innerHTML = `<div class="empty" style="color:#f85149">状态查询失败: ${esc(s.error || "未知错误")}</div>`;
    $("#perp-detail").innerHTML = "";
    return;
  }

  const running = s.process_running;
  const stale = s.heartbeat_stale;
  const pos = Array.isArray(s.positions) ? s.positions : [];
  const hasPos = pos.length > 0;
  const cov = s.native_stop_coverage || {covered: 0, uncovered: 0};
  const alerts = s.alerts || [];
  const hasCritical = alerts.some(a => a.level === "critical");
  const eq = typeof s.usdt_equity === "number" ? s.usdt_equity : 0;
  const cash = typeof s.usdt_cash === "number" ? s.usdt_cash : 0;
  const ws = s.websocket || {};
  const metrics = s.execution_metrics || {};
  const reliability = s.reliability_history || {};
  const totalP95 = metrics.total_ms && typeof metrics.total_ms.p95 === "number"
    ? `${metrics.total_ms.p95.toFixed(1)}ms` : "无样本";
  const reliabilityLabel = reliability.status === "collecting" && reliability.valid_chain
    ? "采集中"
    : reliability.status === "invalid_chain"
      ? "链校验失败"
      : reliability.status === "no_history"
        ? "尚未开始"
        : "未知";
  const reliabilityColor = reliability.status === "invalid_chain"
    ? "neg"
    : reliability.valid_chain ? "pos" : "";

  // 进程状态色：有仓+未运行/陈旧=红；空仓+未运行=灰；运行中=绿
  const runColor = running ? "pos" : (hasPos ? "neg" : "");
  const runLabel = running ? "运行中" : (hasPos ? "未运行(有仓!)" : "未运行");
  const hbLabel = stale ? "陈旧" : "新鲜";

  const items = [
    ["进程状态", runLabel, runColor],
    ["心跳", hbLabel, stale && hasPos ? "neg" : ""],
    ["USDT权益", fmt(eq), ""],
    ["可用", fmt(cash), ""],
    ["持仓数", pos.length, hasPos ? "" : ""],
    ["止损覆盖", `${cov.covered}/${cov.covered + cov.uncovered}`, cov.uncovered > 0 ? "neg" : "pos"],
    ["普通挂单", Array.isArray(s.open_orders) ? s.open_orders.length : "?", ""],
    ["算法止损", Array.isArray(s.pending_algo_stops) ? s.pending_algo_stops.length : "?", ""],
    ["WebSocket", ws.connected ? "已连接" : "未连接", ws.connected ? "pos" : ""],
    ["成交总延迟P95", totalP95, ""],
    ["长期可靠性证据", reliabilityLabel, reliabilityColor],
  ];
  $("#perp-cards").innerHTML = items.map(([l,v,c]) =>
    `<div class="card"><div class="label">${l}</div><div class="value ${c}">${v}</div></div>`).join("");

  // 告警列表
  let alertHtml = "";
  if (alerts.length) {
    alertHtml = `<div class="panel" style="margin-bottom:14px;${hasCritical ? "border-color:#f85149" : ""}">
      <h3 style="${hasCritical ? "color:#f85149" : ""}">告警 (${alerts.length})</h3>
      <div>${alerts.map(a => {
        const c = a.level === "critical" ? "#f85149" : a.level === "warn" ? "#d29922" : "#8b949e";
        return `<div style="color:${c};margin:4px 0">[${a.level.toUpperCase()}] ${esc(a.message)}</div>`;
      }).join("")}</div></div>`;
  }

  // 持仓表
  let posHtml = "";
  if (hasPos) {
    posHtml = `<div class="panel" style="margin-bottom:14px"><h3>持仓</h3><table>
      <tr><th class="left">标的</th><th>数量</th><th>开仓价</th><th>保证金</th><th>止损覆盖</th></tr>` +
      pos.map(p => {
        const covered = (s.managed_stops || []).some(m => m.symbol === p.symbol);
        return `<tr><td class="left">${esc(p.symbol)}</td><td>${fmt(p.qty,6)}</td>
          <td>${fmt(p.entry,4)}</td><td>${fmt(p.margin)}</td>
          <td class="${covered ? "pos" : "neg"}">${covered ? "有" : "无!"}</td></tr>`;
      }).join("") + "</table></div>";
  } else {
    posHtml = `<div class="panel" style="margin-bottom:14px"><h3>持仓</h3><div class="empty">空仓</div></div>`;
  }

  // 算法止损表
  const algoStops = Array.isArray(s.pending_algo_stops) ? s.pending_algo_stops : [];
  let algoHtml = "";
  if (algoStops.length) {
    algoHtml = `<div class="panel" style="margin-bottom:14px"><h3>交易所 pending 算法止损</h3><table>
      <tr><th class="left">instId</th><th>方向</th><th>张数</th><th>触发价</th><th>类型</th><th>algoId尾</th></tr>` +
      algoStops.map(a => `<tr><td class="left">${esc(a.instId)}</td><td>${esc(a.side)}</td>
        <td>${esc(a.sz)}</td><td>${esc(a.slTriggerPx)}</td><td>${esc(a.slTriggerPxType)}</td>
        <td>${esc(a.algoIdTail)}</td></tr>`).join("") + "</table></div>";
  }

  // 心跳详情
  const hb = s.heartbeat;
  let hbHtml = "";
  if (hb) {
    hbHtml = `<div class="panel"><h3>心跳详情</h3><div style="font-size:12px;color:var(--muted)">
      ${hb.error ? esc("损坏: " + hb.error) : ""}
      ${hb.heartbeat_at ? `heartbeat_at: ${esc(hb.heartbeat_at)}<br>` : ""}
      ${hb.last_closed_bar_at ? `last_closed_bar: ${esc(hb.last_closed_bar_at)}<br>` : ""}
      ${hb.last_exchange_sync_at ? `last_sync: ${esc(hb.last_exchange_sync_at)}<br>` : ""}
      ${hb.last_error ? `<span style="color:#f85149">last_error: ${esc(hb.last_error)}</span><br>` : ""}
      ${hb.config_hash ? `config: ${esc(hb.config_hash.slice(0,12))}<br>` : ""}
      ${hb.native_stop_coverage ? `coverage: ${hb.native_stop_coverage.covered}c/${hb.native_stop_coverage.uncovered}u<br>` : ""}
    </div></div>`;
  } else {
    hbHtml = `<div class="panel"><h3>心跳</h3><div class="empty">无心跳文件（进程未运行）</div></div>`;
  }

  const metricHtml = `<div class="panel" style="margin-top:14px"><h3>执行质量（最近${metrics.samples || 0}个样本）</h3>
    <div style="font-size:12px;color:var(--muted)">
      WS: ${ws.connected ? "connected" : "disconnected"}；重连 ${ws.reconnect_count || 0} 次；
      最近事件 ${esc(ws.last_event_kind || "-")} ${esc(ws.last_event_at || "-")}<br>
      filled=${metrics.filled || 0} errors=${metrics.errors || 0}<br>
      signal→submit P95: ${metrics.signal_to_submit_ms && metrics.signal_to_submit_ms.p95 != null ? fmt(metrics.signal_to_submit_ms.p95,1)+"ms" : "-"}<br>
      submit→ack P95: ${metrics.submit_to_ack_ms && metrics.submit_to_ack_ms.p95 != null ? fmt(metrics.submit_to_ack_ms.p95,1)+"ms" : "-"}<br>
      ack→fill P95: ${metrics.ack_to_fill_ms && metrics.ack_to_fill_ms.p95 != null ? fmt(metrics.ack_to_fill_ms.p95,1)+"ms" : "-"}<br>
      slippage P95: ${metrics.slippage_bps && metrics.slippage_bps.p95 != null ? fmt(metrics.slippage_bps.p95,2)+"bp" : "-"}
    </div></div>`;

  const reliabilityErrors = Array.isArray(reliability.errors)
    ? reliability.errors.map(esc).join("；")
    : "";
  const reliabilityHtml = `<div class="panel" style="margin-top:14px;${reliability.status === "invalid_chain" ? "border-color:#f85149" : ""}">
    <h3 style="${reliability.status === "invalid_chain" ? "color:#f85149" : ""}">长期 Demo 可靠性证据</h3>
    <div style="font-size:12px;color:var(--muted)">
      状态: ${esc(reliabilityLabel)}；哈希链: ${reliability.valid_chain ? "有效" : "未证明"}；
      样本 ${esc(reliability.samples || 0)}；session ${esc(reliability.sessions || 0)}；
      观察跨度 ${fmt(reliability.calendar_span_hours || 0, 2)}h<br>
      session内最大采样间隔: ${reliability.max_intrasession_gap_seconds == null ? "-" : fmt(reliability.max_intrasession_gap_seconds, 1)+"s"}；
      无止损样本 ${esc(reliability.uncovered_stop_samples || 0)}；
      错误样本 ${esc(reliability.last_error_samples || 0)}；
      WS断开样本 ${esc(reliability.ws_disconnected_samples || 0)}<br>
      ${reliabilityErrors ? `<span style="color:#f85149">链错误: ${reliabilityErrors}</span><br>` : ""}
      <span>只读描述性执行证据，不代表 alpha、SLO 达标、策略晋级或真实资金许可。</span>
    </div></div>`;

  $("#perp-detail").innerHTML = alertHtml + posHtml + algoHtml + hbHtml + metricHtml + reliabilityHtml;
}
loaders.perp = loadPerp;
