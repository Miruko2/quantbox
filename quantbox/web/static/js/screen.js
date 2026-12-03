/* ---------- A股选股 ---------- */
let scData = null, scTrack = "smart";
async function loadScreen() {
  const d = await api("/api/screens");
  const sel = $("#sc-date");
  if (!d.dates.length) { $("#sc-table").innerHTML = `<div class="empty">暂无选股报告, 先运行: python -m quantbox.cli screen</div>`; return; }
  sel.innerHTML = d.dates.map(x=>`<option>${esc(x)}</option>`).join("");
  scData = d.latest;
  renderScreen();
  sel.onchange = async () => { scData = await api("/api/screen/"+sel.value); renderScreen(); };
}
document.getElementById("sc-track").addEventListener("click", e => {
  const btn = e.target.closest("button"); if (!btn) return;
  document.querySelectorAll("#sc-track button").forEach(b => b.classList.toggle("on", b===btn));
  scTrack = btn.dataset.v;
  if (scData) renderScreen();
});
function renderScreen() {
  const r = scData;
  const cal = r.calibrated ? " · 事件权重已校准" : "";
  const radar = r.radar || {};
  const at = radar.collected_at ? ` · 事件快照 ${esc(radar.collected_at.slice(0,16))}` : "";
  const fails = radar.failures && radar.failures.length
    ? ` · <span style="color:#d29922" title="${esc(radar.failures.join(', '))}">⚠ ${radar.failures.length} 个事件源失败</span>`
    : "";
  // B4: 大盘 regime 红绿灯
  const rg = r.regime;
  const rgColors = {risk_on:"#3fb950", risk_off:"#f85149", neutral:"#d29922"};
  const rgBadge = rg && rg.state && rg.state !== "unknown"
    ? ` · <span style="color:${rgColors[rg.state]||"var(--muted)"}" title="${esc(rg.advice||"")}">● ${esc(rg.state)} (偏离MA200 ${(rg.close_vs_ma200*100).toFixed(1)}%, 波动分位${(rg.vol_pct*100).toFixed(0)}%)</span>`
    : "";
  // 数据降级警告: 快照降级/事件源大面积失败时榜单可信度下降, 醒目红条置顶
  const warns = r.data_warnings || [];
  const warnBanner = warns.length
    ? `<div style="background:#3d1c1c;border:1px solid #f85149;border-radius:6px;padding:8px 12px;margin-bottom:8px;color:#f85149;font-size:13px">
        ⚠ 数据降级警告（榜单可信度下降）<ul style="margin:4px 0 0;padding-left:18px">${warns.map(w=>`<li>${esc(w)}</li>`).join("")}</ul>
      </div>`
    : "";
  $("#sc-stats").innerHTML = warnBanner + `全市场 ${r.universe_size} 只 → 风险过滤后 ${r.after_risk_filter} 只${cal}${at}${fails}${rgBadge}`;
  // 主榜=聪明钱(smart), legacy_combined 走通用 track 渲染
  if (scTrack === "legacy_combined") renderTrackTable(r, scTrack);
  else if (scTrack === "main") renderTrackTable(r, "smart");
  else renderTrackTable(r, scTrack);
  renderRadar(r.radar);
}
function actBadge(action, note) {
  if (!action) return "-";
  return `<span class="badge ${ACT_CLS[action]||'b-wait'}" title="${esc(note||'')}">${esc(action)}</span>`;
}
function renderMainTable(r) {
  const hasNews = r.picks.length && r.picks[0].news_count !== undefined;
  const hasEvents = r.picks.length && r.picks[0].event_score !== undefined;
  const hasAct = r.picks.length && r.picks[0].action !== undefined;
  const hasInd = r.picks.length && r.picks[0].industry !== undefined;
  $("#sc-table").innerHTML = r.picks.length ? `<table><tr>
    <th class="left">代码</th><th class="left">名称</th>${hasInd ? '<th class="left">行业</th>' : ''}<th>现价</th><th>总分</th>
    ${hasEvents ? '<th>技术</th><th>事件</th><th>位置</th><th>RS</th>' : ''}
    ${hasAct ? '<th>操作建议</th>' : ''}
    <th class="left">入选理由</th>
    ${hasEvents ? '<th class="left">事件标签</th>' : ''}
    ${hasNews ? '<th class="left">最新消息</th>' : ''}</tr>` +
    r.picks.map(p => `<tr>
      <td class="left">${symCell(p.symbol, "ashare")}</td><td class="left">${esc(p.name)}</td>
      ${hasInd ? `<td class="left" style="color:var(--muted)">${esc(p.industry ?? "-")}</td>` : ''}
      <td>${fmt(p.close)}</td><td><b>${p.score}</b></td>
      ${hasEvents ? `<td>${p.tech_score ?? "-"}</td>
      <td class="${cls(p.event_score)}">${p.event_score > 0 ? "+" + p.event_score : (p.event_score ?? 0)}</td>
      <td>${p.pos_250d != null ? (p.pos_250d*100).toFixed(0)+"%" : "-"}</td>
      <td class="${cls(p.rs20)}">${p.rs20 != null ? pct(p.rs20) : "-"}</td>` : ''}
      ${hasAct ? `<td>${actBadge(p.action, p.action_note)}</td>` : ''}
      <td class="left reasons">${esc(p.reasons)}</td>
      ${hasEvents ? `<td class="left reasons">${esc(p.event_tags ?? "")}</td>` : ''}
      ${hasNews ? `<td class="left reasons">${esc(p.latest_news ?? "")}</td>` : ''}</tr>`).join("") + "</table>"
    : `<div class="empty">该日无符合条件股票</div>`;
}
const TRACK_COLS = {
  tech: [["symbol","代码","left"],["name","名称","left"],["industry","行业","left"],["close","现价"],["score","技术分"],["pos_250d","位置"],["rs20","RS"],["action","操作建议"],["detail","理由","left"]],
  smart: [["symbol","代码","left"],["name","名称","left"],["industry","行业","left"],["close","现价"],["score","得分"],["event_score","事件分"],["suggested_pos","建议仓位"],["pos_250d","位置"],["rs20","RS"],["action","操作建议"],["detail","事件标签","left"]],
  forecast: [["symbol","代码","left"],["name","名称","left"],["industry","行业","left"],["close","现价"],["ftype","类型"],["change_pct","幅度%"],["notice_date","公告日"],["quality","质量"],["pos_250d","位置"],["action","操作建议"]],
  ml: [["symbol","代码","left"],["name","名称","left"],["industry","行业","left"],["close","现价"],["score","ML分"],["pos_250d","位置"],["rs20","RS"],["detail","说明","left"]],
  legacy_combined: [["symbol","代码","left"],["name","名称","left"],["industry","行业","left"],["close","现价"],["score","总分"],["tech_score","技术"],["event_score","事件"],["pos_250d","位置"],["rs20","RS"],["action","操作建议"],["detail","理由","left"],["event_tags","事件标签","left"]],
};
function renderTrackTable(r, key) {
  const tr = (r.tracks || {})[key];
  if (!tr || !(tr.rows||[]).length) {
    $("#sc-table").innerHTML = `<div class="empty">该榜单为空（旧报告需重跑 screen 生成）</div>`; return;
  }
  const cols = TRACK_COLS[key];
  $("#sc-table").innerHTML = `<div style="color:var(--muted);margin-bottom:8px;font-size:13px">${esc(tr.title)}</div>` +
    `<table><tr>` + cols.map(c=>`<th class="${c[2]||''}">${esc(c[1])}</th>`).join("") + `</tr>` +
    tr.rows.map(row => `<tr>` + cols.map(c => {
      let v = row[c[0]];
      if (c[0] === "symbol") return `<td class="${c[2]||''}">${symCell(v, "ashare")}</td>`;
      if (c[0] === "action") return `<td>${actBadge(v, row.action_note)}</td>`;
      if (c[0] === "pos_250d") v = v != null ? (v*100).toFixed(0)+"%" : "-";
      else if (c[0] === "rs20") return `<td class="${cls(v)}">${v != null ? pct(v) : "-"}</td>`;
      else if (c[0] === "close") v = fmt(v);
      else if (c[0] === "score" || c[0] === "event_score") v = `<b>${v}</b>`;
      else if (c[0] === "suggested_pos") {
        const pos = Number(v);
        return `<td>${v != null && Number.isFinite(pos) ? `<b style="color:var(--blue)">${pos.toFixed(1)}%</b>` : "-"}</td>`;
      }
      return `<td class="${c[2]||''}">${c[0]==="score"||c[0]==="event_score" ? v : esc(v ?? "")}</td>`;
    }).join("") + `</tr>`).join("") + `</table>`;
}
function renderRadar(radar) {
  const box = $("#sc-radar");
  if (!radar || !radar.sections || !radar.sections.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<div class="panel"><h3>事件雷达（领先信号 · ${esc(radar.collected_at ?? "")}）</h3>
    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(430px,1fr));gap:14px">` +
    radar.sections.filter(s => (s.rows||[]).length).map(s => `
      <div>
        <div style="color:var(--muted);margin:6px 0;font-size:13px">${esc(s.title)}</div>
        <table><tr>${s.columns.map(c=>`<th class="left">${esc(c.label)}</th>`).join("")}</tr>
        ${s.rows.map(row=>`<tr>${s.columns.map(c=>`<td class="left">${esc(row[c.key] ?? "")}</td>`).join("")}</tr>`).join("")}
        </table>
      </div>`).join("") +
    `</div>${radar.failures && radar.failures.length ? `<div style="color:var(--muted);font-size:12px;margin-top:8px">失败源(代理拦截): ${esc(radar.failures.join(", "))}</div>` : ""}</div>`;
}
loaders.screen = loadScreen;
