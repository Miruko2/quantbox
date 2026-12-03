/* ============================================================
 * paper.js — 模拟交易页（M1 去杠杆反转，纸面记账，只读）
 *   数据: GET /api/paper-trading?capital_usdt=N（只读账本 + 最近一次读数制品）
 *   页面没有任何会触发读取、改参数或下单的按钮；"刷新"只是重新拉一次接口。
 * 依赖: api.js（$/fmt/esc/api/chart/GRID/AXIS/loaders）、echarts.min.js
 *       调色板 QB_C（api.js）；点阵图元 qbDotArea/qbDotBars/qbDotCalendar、qbOnResize、qbPageReady、
 *       弹出窗口 qbPopOpen/qbPopClose（qb_ui.js；结果筛选的滑块由 qb_ui.js 按 .seg.qb-slide 自动接上）；
 *       交易周报卡片的背景图用 qb_ui.js 的壁纸函数 qbWpFetch/qbWpSlot，减少动效看 QB_RM
 * ============================================================ */

const PP = {
  data: null,
  capital: 10000,  // 虚拟本金固定 1 万，不提供切换
  filter: "all",
  symbol: "",
  page: 0,
  pageSize: 20,
};

const PP_STATUS = {
  ok: ["正常", QB_C.green],
  stale: ["数据落后", QB_C.amber],
  absent: ["暂无读数", QB_C.muted],
  invalid: ["校验失败", QB_C.red],
};

function ppSigned(v, d = 2) {
  return v == null || isNaN(v) ? "-" : (v > 0 ? "+" : "") + fmt(v, d);
}
function ppPct(v, d = 2) {
  return v == null || isNaN(v) ? "-" : (v > 0 ? "+" : "") + (v * 100).toFixed(d) + "%";
}
function ppPctPlain(v, d = 1) {
  return v == null || isNaN(v) ? "-" : (v * 100).toFixed(d) + "%";
}
function ppNum(v, d = 3) {
  return v == null || isNaN(v) ? "-" : Number(v).toFixed(d);
}
function ppTime(s) {
  return s ? esc(String(s).replace("T", " ").slice(0, 16)) : "-";
}
function ppPrice(v) {
  if (v == null || isNaN(v)) return "-";
  const n = Number(v);
  const d = Math.abs(n) >= 100 ? 2 : Math.abs(n) >= 1 ? 4 : 6;
  return n.toFixed(d);
}
function ppSide(side) {
  if (side === "long") return `<span class="tag long">多</span>`;
  if (side === "short") return `<span class="tag short">空</span>`;
  return esc(side || "-");
}
function ppBadge(status) {
  const [text, color] = PP_STATUS[status] || [status || "未知", QB_C.muted];
  return `<span class="status-pill" style="color:${color};border-color:${color}">${esc(text)}</span>`;
}
function ppSetPressed(groupSel, value) {
  document.querySelectorAll(`${groupSel} button`).forEach(b => {
    const on = b.dataset.v === String(value);
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", on ? "true" : "false");
  });
}

function ppBusy(on) {
  document.querySelectorAll("[data-pp-refresh]").forEach(b => {
    b.classList.toggle("busy", on);
    b.disabled = on;
  });
}

async function loadPaperTrading() {
  if (!$("#pp-status-line")) return;
  ppBusy(true);
  try {
    PP.data = await api(`/api/paper-trading?capital_usdt=${encodeURIComponent(PP.capital)}`);
  } catch (e) {
    const dot = `<i style="--pp-dot:${QB_C.red}"></i>`;
    $("#pp-status-line").innerHTML = $("#pp-pill").innerHTML = `${dot}读取失败`;
    $("#pp-warnings").innerHTML = `<div class="panel" role="alert" style="color:var(--red)">${esc(e.message || e)}</div>`;
    if (typeof qbPageReady === "function") qbPageReady();  // 读取失败也揭幕（qb_ui.js 的启动门）
    return;
  } finally {
    ppBusy(false);
  }
  ppRender();
  if (typeof qbPageReady === "function") qbPageReady();  // 首屏画完：壁纸也就绪时揭幕
}

function ppRender() {
  const d = PP.data || {};
  const read = d.read || {};
  const m5 = (d.metrics || {})["5x"] || {};
  const m1 = (d.metrics || {})["1x"] || {};

  ppRenderPills(d);
  const warnings = [...(d.warnings || []), ...(d.errors || []).filter(() => d.status === "invalid")];
  $("#pp-warnings").innerHTML = warnings.length
    ? `<div class="panel" role="status" style="color:var(--amber)">${warnings.map(w => "• " + esc(w)).join("<br>")}</div>`
    : "";
  ppRenderFoot(d);

  if (!read.as_of) {
    ["pp-open", "pp-trades", "pp-compare", "pp-symbols", "pp-pager", "pp-meta", "pp-trade-count"].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.innerHTML = "";
    });
    ppClearTop();
    ppClearDots();
    ppWkRender(d);
    ppRenderMeta(d);
    return;
  }

  ppRenderTop(d);
  ppRenderCharts(d);
  ppRenderOpen(d);
  ppPopulateSymbols(d);
  ppRenderTrades();
  ppRenderCompare(d, m5, m1);
  ppRenderSymbols(d);
  ppWkRender(d);  // 两张表画完再画：电脑上卡片的高度取决于按币统计有多长
  ppRenderMeta(d);
  ppRenderDots(d);
}

/* ---- 首屏（照 v3 效果图）：状态胶囊、英雄卡、6 个点阵小卡、当前持仓摘要、最近成交、声明 ---- */
const PP_DOT_COLORS = {pos: [QB_C.green, "glowG"], neg: [QB_C.red, "glowR"], warn: [QB_C.amber, "glowA"], "": ["#eef3fb", "glowW"]};
const PP_PILL_TEXT = {ok: "运行中", stale: "数据落后", absent: "暂无读数", invalid: "校验失败"};
function ppPhone() { return window.matchMedia("(max-width: 760px)").matches; }
function ppMoney(v) {
  return v == null || isNaN(v) ? "-" : (v > 0 ? "+" : v < 0 ? "-" : "") + fmt(Math.abs(v), 2);
}
/* 点阵数字；字库外字符（比如 "-" 表示的缺值）退回普通文字 */
function ppDots(text, tone, size) {
  const [color, glow] = PP_DOT_COLORS[tone] || PP_DOT_COLORS[""];
  const svg = qbDm(text, {...size, color, glow});
  return svg ? `${svg}<span class="sr-only">${esc(text)}</span>` : `<span class="t ${tone}">${esc(text)}</span>`;
}
function ppMdhm(t) {  // "2026-10-25 17:00:00" -> "10-25 17:00"
  const s = String(t || "").replace("T", " ");
  return s.length >= 16 ? esc(s.slice(5, 16)) : esc(s || "-");
}
function ppRenderPills(d) {
  const read = d.read || {};
  const color = (PP_STATUS[d.status] || [null, QB_C.muted])[1];
  const word = PP_PILL_TEXT[d.status] || d.status || "未知";
  const age = read.data_age_hours == null ? "" : `，${fmt(read.data_age_hours, 0)} 小时前`;
  const title = read.as_of ? `数据截至 ${String(read.as_of).slice(0, 16)} UTC${age}` : (d.errors || []).join("；");
  const dot = `<i style="--pp-dot:${color}"></i>`;
  const long = $("#pp-status-line"), short = $("#pp-pill");
  // 顶栏较窄时 CSS 隐藏 .pp-lw，只留时间
  long.innerHTML = read.as_of
    ? `${dot}<span class="pp-lw">${esc(word)} · 数据截至 </span>${ppMdhm(read.as_of)} UTC`
    : `${dot}${esc(word)}`;
  short.innerHTML = read.as_of ? `${dot}${ppMdhm(read.as_of)} UTC` : `${dot}${esc(word)}`;
  long.title = short.title = title;
}
/* 声明一行：手机上只在 "· " 后面换行，词和日期不拆开 */
function ppRenderFoot(d) {
  const el = $("#pp-foot");
  const fr = String((d.strategy || {}).final_read_earliest || "");
  const day = /^\d{4}-\d{2}-\d{2}/.test(fr) ? fr.slice(0, 10) : fr;  // 展示文字，不解析
  const parts = ["模拟交易", "不下单", "不构成交易建议", `中途读数仅展示${day ? `，判决最早 ${day}` : ""}`];
  el.replaceChildren();
  parts.forEach((t, i) => {
    if (i) el.append("\u00a0· ");
    const s = document.createElement("span");
    s.className = "pp-nw";
    s.textContent = t;
    el.append(s);
  });
}
/* 服务器的模拟盘任务每天北京时间 11:40、22:40 各跑一次（有几分钟随机延迟） */
function ppNextRun() {
  const bj = new Date(Date.now() + 8 * 3600 * 1000);
  const mins = bj.getUTCHours() * 60 + bj.getUTCMinutes();
  return mins < 11 * 60 + 40 || mins >= 22 * 60 + 40 ? "11:40" : "22:40";
}
const PP_TOP_IDS = ["pp-hero", "pp-hero-sub", "pp-chips", "pp-stats", "pp-open-sum", "pp-next-run", "pp-recent", "pp-recent-note"];
function ppClearTop() {
  PP_TOP_IDS.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = "";
  });
}
/* extra = 手机首屏不显示（同效果图只留 4 个；数值在下方明细的对比表里都有） */
function ppStat(label, text, tone, unit, title, extra) {
  return `<div class="card pp-stat${extra ? " pp-x" : ""}"${title ? ` title="${esc(title)}"` : ""}><div class="pp-lbl">${esc(label)}</div>`
    + `<div class="v">${ppDots(text, tone, qbDmSize(false))}${unit ? `<span class="u">${esc(unit)}</span>` : ""}</div></div>`;
}
function ppRenderTop(d) {
  const acct = d.account || {};
  const m5 = (d.metrics || {})["5x"] || {};
  const pnl = acct.closed_pnl_usdt;
  const mdd = acct.max_drawdown_pct;
  const pct1 = v => v == null || isNaN(v) ? "-" : (v * 100).toFixed(1) + "%";

  // 大数字按卡片宽度放大到约八成宽（照效果图的比例）；页面隐藏、量不到宽度时用固定尺寸
  const heroEl = $("#pp-hero");
  const heroText = ppMoney(pnl);
  const heroW = heroEl.clientWidth;
  const heroSize = heroW
    ? qbDmFit(heroText, heroW, ppPhone() ? {min: 5, max: 7.2, fill: 0.92} : {min: 7, max: 10.6, fill: 0.8})
    : qbDmSize(true);
  heroEl.innerHTML = ppDots(heroText, cls(pnl), heroSize);
  const cap = Number(acct.capital_usdt);
  const ret = `<b class="${cls(acct.return_on_capital)}">${ppPct(acct.return_on_capital)}</b>`;
  const dd = `<b class="${mdd < 0 ? "neg" : ""}">${ppPct(mdd)}</b>`;
  // 电脑一整行；手机上本金已在标题行的按钮里，这里不再重复
  $("#pp-hero-sub").innerHTML = `<span class="pp-d">USDT · 虚拟本金 <b>${fmt(cap, 0)}</b> · 收益率 ${ret} · 最大回撤 ${dd}</span>`
    + `<span class="pp-m">USDT · 收益率 ${ret} · 最大回撤 ${dd}</span>`;
  $("#pp-chips").innerHTML = `<span class="pp-chip">已平仓 <b>${esc(String(m5.n ?? 0))}</b> 笔</span>`
    + `<span class="pp-chip">胜率 <b>${pct1(m5.positive_rate)}</b></span>`
    + `<span class="pp-chip">强平 <b class="warn">${esc(String(m5.liquidations ?? 0))}</b> 次</span>`
    + `<span class="pp-chip">平仓日 <b>${esc(String(m5.active_days ?? 0))}</b></span>`;

  const pf = m5.profit_factor == null || isNaN(m5.profit_factor) ? "-" : Number(m5.profit_factor).toFixed(2);
  const pnl1 = acct.closed_pnl_1x_usdt;
  $("#pp-stats").innerHTML = [
    ppStat("胜率", pct1(m5.positive_rate), "", "", `盈亏比 ${pf} · 每笔中位 ${ppPct(m5.median)}`),
    ppStat("最大回撤", mdd == null || isNaN(mdd) ? "-" : (mdd * 100).toFixed(2) + "%", mdd < 0 ? "neg" : "", "",
      `${ppSigned(acct.max_drawdown_usdt)} USDT`),
    ppStat("已平仓", String(m5.n ?? 0), "", "笔",
      `${m5.active_days ?? 0} 个平仓日 · 强平 ${m5.liquidations ?? 0} 次`),
    ppStat("盈亏比", pf, "", "", `每笔平均 ${ppPct(m5.mean)}（占保证金）`, true),
    ppStat("最好 3 天占净利", pct1(m5.top3_days_share), "warn", "", "越高越依赖少数几天，样本越不稳", true),
    ppStat("1x 对照", ppMoney(pnl1), cls(pnl1), "USDT",
      `同一批信号不加杠杆 · ${ppPct(acct.return_on_capital_1x)}`),
  ].join("");

  // 当前持仓摘要（完整表在下方明细）
  const open = d.open_positions || [];
  $("#pp-next-run").textContent = `下次更新约 ${ppNextRun()}`;
  $("#pp-open-sum").innerHTML = open.length
    ? open.slice(0, 4).map(r => `<div class="pp-trow"><b>${esc(r.symbol)}</b>${ppSide(r.side)}`
        + `<span class="hint">${r.status === "liquidated" ? `<span class="tag liq">${esc(r.status_zh)}</span>` : esc(r.status_zh || "")}</span>`
        + `<span class="pp-mono ${cls(r.mark_pnl_usdt)}">${ppSigned(r.mark_pnl_usdt)}</span></div>`).join("")
      + (open.length > 4 ? `<div class="hint" style="margin-top:8px">共 ${open.length} 笔，完整列表见下方明细</div>` : "")
    : `<div class="pp-empty">${ppDots("0", "", {pitch: 6, r: 2.3})}`
      + `<p>截至最近一次读数没有持仓。<br>信号出现后，这里列出方向、入场价和浮动盈亏。</p></div>`;

  // 最近成交（接口按平仓时间倒序）
  const trades = d.trades || [];
  $("#pp-recent-note").textContent = trades.length ? `共 ${trades.length} 笔 · 可筛选 ↓` : "";
  $("#pp-recent").innerHTML = trades.length
    ? trades.slice(0, 4).map(t => `<div class="pp-trow"><b>${esc(t.symbol)}</b>${ppSide(t.side)}`
        + `<span class="pp-mono hint">${ppMdhm(t.exit_ts)}</span>`
        + `<span class="pp-mono ${cls(t.pnl_usdt)}">${ppSigned(t.pnl_usdt)}</span></div>`).join("")
    : `<div class="hint">还没有平仓的模拟交易</div>`;
}

/* ---- 点阵图（qb_ui.js 的图元）：资金曲线、每日盈亏、日历；只用已拿到的数据，不发请求 ---- */
const PP_DOT_IDS = ["pp-dots-equity", "pp-dots-equity-note", "pp-dots-equity-ends", "pp-dots-cal",
  "pp-dots-cal-note", "pp-dots-daily", "pp-dots-daily-note", "pp-dots-daily-ends"];
function ppClearDots() {
  PP_DOT_IDS.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = "";
  });
}
function ppMd(t) { return esc(String(t || "").slice(5, 10)); }
function ppRenderDots(d) {
  const read = d.read || {};
  const eqEl = document.getElementById("pp-dots-equity");
  if (!eqEl || !read.as_of) { ppClearDots(); return; }
  const acct = d.account || {};
  const curve = d.equity_curve || [];
  const daily = d.daily || [];
  const capital = Number(acct.capital_usdt) || PP.capital;
  const phone = ppPhone();
  // 起点：成员窗口开始；取不到时用资金曲线第一个点
  const mStart = (d.membership || {}).start;
  const t0 = mStart && !isNaN(qbMs(mStart)) ? mStart : (curve.length ? curve[0].t : null);
  const ends = (a, b) => `<span>${ppMd(a)}</span><span>${ppMd(b)}</span>`;

  const eqPitch = phone ? 9.8 : 9.6;
  const cols = Math.max(24, Math.min(72, Math.floor((eqEl.clientWidth || 600) / eqPitch)));
  const eq = t0 ? qbDotArea(curve, {t0, t1: read.as_of, cols, rows: phone ? 11 : 13, pitch: eqPitch, r: 3.0}) : null;
  eqEl.innerHTML = eq ? eq.svg : "";
  $("#pp-dots-equity-note").textContent = eq ? `${fmt(eq.lo, 0)} → ${fmt(eq.hi, 0)} USDT` : "";
  $("#pp-dots-equity-ends").innerHTML = eq ? ends(t0, read.as_of) : "";

  const calEl = document.getElementById("pp-dots-cal");
  const calPitch = phone ? 27 : 28;
  const cal = t0 ? qbDotCalendar(daily, {d0: t0, d1: read.as_of, full: capital * 0.015, pitch: calPitch,
    r: phone ? 9.2 : 9.5, maxWeeks: Math.max(4, Math.floor(((calEl.clientWidth || 300) - 20) / calPitch))}) : null;
  calEl.innerHTML = cal ? cal.svg : "";
  $("#pp-dots-cal-note").textContent = cal ? "颜色越亮，当天盈亏越大" : "";

  const barEl = document.getElementById("pp-dots-daily");
  const unit = capital * 0.0025;
  const bars = t0 ? qbDotBars(daily, {d0: t0, d1: read.as_of, unit, up: 12, down: 7, pitch: 9.0, r: 2.9,
    maxCols: Math.max(14, Math.floor((barEl.clientWidth || 600) / 9.0))}) : null;
  barEl.innerHTML = bars ? bars.svg : "";
  $("#pp-dots-daily-note").textContent = bars ? `每点 ${fmt(unit, unit < 10 ? 1 : 0)} USDT · 按平仓日（UTC）` : "";
  $("#pp-dots-daily-ends").innerHTML = bars ? ends(bars.first, bars.last) : "";
}

function ppRenderCharts(d) {
  const curve = d.equity_curve || [];
  const acct = d.account || {};
  const xs = curve.map(p => String(p.t).slice(0, 16));
  const last = curve[curve.length - 1] || {};
  const axisText = {color: QB_C.muted};

  const eqEl = document.getElementById("pp-equity");
  eqEl.setAttribute("aria-label",
    `资金曲线：起点 ${fmt(acct.capital_usdt, 0)} USDT，最新 5x ${fmt(last.equity_5x, 2)} USDT，1x ${fmt(last.equity_1x, 2)} USDT`);
  $("#pp-equity-text").textContent = eqEl.getAttribute("aria-label");
  chart("pp-equity").setOption({
    backgroundColor: "transparent",
    animation: false,
    grid: {...GRID, left: 70},
    tooltip: {trigger: "axis", valueFormatter: v => fmt(v, 2) + " USDT"},
    legend: {data: ["5x（主指标）", "1x（对照）"], textStyle: axisText, top: 0},
    xAxis: {type: "category", data: xs, boundaryGap: false, ...AXIS},
    yAxis: {type: "value", scale: true, ...AXIS},
    series: [
      {name: "5x（主指标）", type: "line", step: "end", showSymbol: false,
       data: curve.map(p => p.equity_5x), lineStyle: {color: QB_C.blue, width: 2}, itemStyle: {color: QB_C.blue}},
      {name: "1x（对照）", type: "line", step: "end", showSymbol: false,
       data: curve.map(p => p.equity_1x), lineStyle: {color: QB_C.muted, width: 1.5, type: "dashed"}, itemStyle: {color: QB_C.muted}},
    ],
  }, true);

  const ddEl = document.getElementById("pp-drawdown");
  ddEl.setAttribute("aria-label", `5x 回撤曲线：最大回撤 ${ppPct(acct.max_drawdown_pct)}`);
  chart("pp-drawdown").setOption({
    backgroundColor: "transparent",
    animation: false,
    grid: {...GRID, left: 60},
    tooltip: {trigger: "axis", valueFormatter: v => (v * 100).toFixed(2) + "%"},
    xAxis: {type: "category", data: xs, boundaryGap: false, ...AXIS},
    yAxis: {type: "value", max: 0, ...AXIS, axisLabel: {color: QB_C.muted, formatter: v => (v * 100).toFixed(1) + "%"}},
    series: [{type: "line", step: "end", showSymbol: false, data: curve.map(p => p.drawdown_5x_pct),
      lineStyle: {color: QB_C.red, width: 1.5}, itemStyle: {color: QB_C.red},
      areaStyle: {color: "rgba(255,122,122,.18)"}}],
  }, true);

  const daily = d.daily || [];
  const dyEl = document.getElementById("pp-daily");
  const winDays = daily.filter(x => x.pnl_5x_usdt > 0).length;
  dyEl.setAttribute("aria-label", `每日盈亏柱状图：${daily.length} 个平仓日，其中盈利 ${winDays} 天`);
  chart("pp-daily").setOption({
    backgroundColor: "transparent",
    animation: false,
    grid: {...GRID, left: 60},
    tooltip: {
      trigger: "axis",
      formatter: ps => {
        const row = daily[ps[0].dataIndex] || {};
        return `${esc(row.date)}<br>5x：${ppSigned(row.pnl_5x_usdt)} USDT<br>1x：${ppSigned(row.pnl_1x_usdt)} USDT`
          + `<br>平仓 ${row.n} 笔${row.liquidations ? `，强平 ${row.liquidations}` : ""}`;
      },
    },
    xAxis: {type: "category", data: daily.map(x => String(x.date).slice(5)), ...AXIS},
    yAxis: {type: "value", ...AXIS},
    series: [{type: "bar", data: daily.map(x => ({
      value: x.pnl_5x_usdt,
      itemStyle: {color: x.pnl_5x_usdt >= 0 ? QB_C.green : QB_C.red},
    }))}],
  }, true);
}

function ppRenderOpen(d) {
  const rows = d.open_positions || [];
  $("#pp-open").innerHTML = rows.length
    ? `<table><caption class="sr-only">当前持仓</caption><tr>
        <th class="left">币</th><th>方向</th><th class="left">状态</th><th>入场 UTC</th><th>入场价</th>
        <th>估值 UTC</th><th>估值价</th><th>浮动盈亏 USDT</th><th>占保证金</th><th>已持有 h</th><th>距平仓 h</th>
      </tr>${rows.map(r => `<tr>
        <td class="left">${esc(r.symbol)}</td><td>${ppSide(r.side)}</td>
        <td class="left">${r.status === "liquidated" ? `<span class="tag liq">${esc(r.status_zh)}</span>` : esc(r.status_zh)}</td>
        <td>${ppTime(r.entry_ts)}</td><td>${ppPrice(r.entry_price)}</td>
        <td>${ppTime(r.marked_at)}</td><td>${ppPrice(r.mark_price)}</td>
        <td class="${cls(r.mark_pnl_usdt)}">${ppSigned(r.mark_pnl_usdt)}</td>
        <td class="${cls(r.mark_net_margin_ret)}">${ppPct(r.mark_net_margin_ret)}</td>
        <td>${ppNum(r.hours_held, 0)}</td><td>${ppNum(r.hours_to_planned_exit, 0)}</td>
      </tr>`).join("")}</table>`
    : `<div class="empty">截至最近一次读数没有未平仓的模拟仓位</div>`;
}

/* 新读数里没有原来选的币了：回到全部币种 */
function ppPopulateSymbols(d) {
  const symbols = new Set((d.trades || []).map(t => t.symbol));
  if (!symbols.has(PP.symbol)) PP.symbol = "";
  ppSymbolLabel();
}
function ppSymbolLabel() {
  const btn = document.getElementById("pp-symbol");
  if (!btn) return;
  btn.querySelector(".qb-pick-v").textContent = PP.symbol || "全部币种";
  btn.classList.toggle("is-set", !!PP.symbol);
}

/* 结果筛选（全部 / 盈利 / 亏损 / 强平） */
function ppOutcomeOk(t) {
  if (PP.filter === "win") return t.pnl_usdt > 0;
  if (PP.filter === "loss") return t.pnl_usdt <= 0;
  if (PP.filter === "liq") return !!t.liquidated;
  return true;
}
function ppFilteredTrades() {
  const all = (PP.data || {}).trades || [];
  return all.filter(t => (!PP.symbol || t.symbol === PP.symbol) && ppOutcomeOk(t));
}

/* ---------- 币种筛选：按钮 + 弹出窗口（qb_ui.js 的 qbPopOpen / qbPopClose，样式在 qb.css） ----------
   每个币显示「当前结果筛选下」的笔数和盈亏合计（5x，USDT）：点了之后表格里就是这些成交；
   这一档里没有成交的币变淡（照样能点）。电脑上打开时光标在搜索框，手机上不弹键盘。 */
const PP_OUTCOME_ZH = {all: "全部已平仓", win: "盈利的成交", loss: "亏损的成交", liq: "强平的成交"};
const PP_ICON_X = `<svg viewBox="0 0 14 14" aria-hidden="true" focusable="false"><path d="M3 3l8 8M11 3l-8 8"/></svg>`;
const PP_ICON_Q = `<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><circle cx="7" cy="7" r="4.6"/><path d="M10.5 10.5 14 14"/></svg>`;
function ppSymPop() {
  let pop = document.getElementById("pp-sym-pop");
  if (pop) return pop;
  pop = document.createElement("div");
  pop.id = "pp-sym-pop";
  pop.className = "qb-pop";
  pop.hidden = true;
  pop.innerHTML = `<div class="qb-pop-scrim" data-qb-pop-close></div>
    <div class="qb-pop-win" role="dialog" aria-modal="true" aria-labelledby="pp-sym-title" aria-describedby="pp-sym-sub" tabindex="-1">
      <div class="qb-pop-head">
        <div><div class="qb-pop-title" id="pp-sym-title"><em>SYMBOL</em>选择币种</div><div class="qb-pop-sub" id="pp-sym-sub"></div></div>
        <button type="button" class="qb-pop-x" data-qb-pop-close aria-label="关闭">${PP_ICON_X}</button>
      </div>
      <label class="qb-pop-search">${PP_ICON_Q}<input type="search" id="pp-sym-q" placeholder="搜索币种，比如 ETH"
        autocomplete="off" spellcheck="false" enterkeyhint="search" aria-label="搜索币种"></label>
      <div class="qb-pop-all" id="pp-sym-all"></div>
      <div class="qb-pop-grid" id="pp-sym-grid" role="group" aria-label="币种"></div>
    </div>`;
  document.body.appendChild(pop);
  const q = pop.querySelector("#pp-sym-q"), grid = pop.querySelector("#pp-sym-grid");
  q.addEventListener("input", () => ppSymSearch(pop));
  q.addEventListener("keydown", e => {  // 回车：只剩一个币时直接选它
    if (e.key !== "Enter") return;
    const hits = grid.querySelectorAll(".qb-pop-opt:not([hidden])");
    if (hits.length === 1) { e.preventDefault(); hits[0].click(); }
  });
  pop.querySelector(".qb-pop-win").addEventListener("click", e => {
    const b = e.target instanceof Element ? e.target.closest(".qb-pop-opt") : null;
    if (!b) return;
    PP.symbol = b.dataset.sym || "";
    PP.page = 0;
    ppSymbolLabel();
    ppRenderTrades();
    qbPopClose(pop);
  });
  document.getElementById("pp-symbol")?.setAttribute("aria-controls", pop.id);
  return pop;
}
function ppSymRender(pop) {
  const stat = new Map();
  ((PP.data || {}).trades || []).forEach(t => {
    if (!stat.has(t.symbol)) stat.set(t.symbol, {n: 0, sum: 0});
    if (!ppOutcomeOk(t)) return;
    const s = stat.get(t.symbol);
    s.n += 1;
    s.sum += Number(t.pnl_usdt) || 0;
  });
  const syms = [...stat.keys()].sort();
  const all = {n: 0, sum: 0};
  stat.forEach(s => { all.n += s.n; all.sum += s.sum; });
  const chip = (sym, label, s, i) => {
    const on = sym === PP.symbol;
    const sum = Math.round(s.sum * 100) / 100;
    return `<button type="button" class="qb-pop-opt${sym ? "" : " all"}${on ? " on" : ""}${s.n ? "" : " is-zero"}"`
      + ` data-sym="${esc(sym)}" aria-pressed="${on}" style="--i:${Math.min(i, 14)}"><b>${esc(label)}</b>`
      + `<span class="qb-pop-m"><i class="${s.n ? cls(sum) : ""}">${s.n ? ppSigned(sum) : "—"}</i><small>${s.n} 笔</small></span></button>`;
  };
  pop.querySelector("#pp-sym-all").innerHTML = chip("", "全部币种", all, 0);
  pop.querySelector("#pp-sym-grid").innerHTML = syms.map((sym, i) => chip(sym, sym, stat.get(sym), i + 1)).join("")
    + `<div class="qb-pop-empty" hidden>没有匹配的币种</div>`;
  pop.querySelector("#pp-sym-sub").textContent =
    `${syms.length} 个币 · 笔数和盈亏（5x，USDT）按${PP_OUTCOME_ZH[PP.filter] || PP_OUTCOME_ZH.all}算`;
}
function ppSymSearch(pop) {
  const q = pop.querySelector("#pp-sym-q").value.trim().toUpperCase();
  let n = 0;
  pop.querySelectorAll("#pp-sym-grid .qb-pop-opt").forEach(b => {
    const hit = !q || b.dataset.sym.toUpperCase().includes(q);
    b.hidden = !hit;
    if (hit) n += 1;
  });
  pop.querySelector(".qb-pop-empty").hidden = n > 0;
}
function ppSymOpen(btn) {
  const pop = ppSymPop();
  ppSymRender(pop);
  const q = pop.querySelector("#pp-sym-q");
  q.value = "";
  const fine = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
  qbPopOpen(pop, btn, fine ? q : null);
  // 选中的币在长列表下面时，滚到窗口中间
  const grid = pop.querySelector("#pp-sym-grid"), on = grid.querySelector(".qb-pop-opt.on");
  grid.scrollTop = on ? Math.max(0, on.offsetTop - (grid.clientHeight - on.offsetHeight) / 2) : 0;
}

function ppRenderTrades() {
  const rows = ppFilteredTrades();
  const pages = Math.max(1, Math.ceil(rows.length / PP.pageSize));
  PP.page = Math.min(PP.page, pages - 1);
  const slice = rows.slice(PP.page * PP.pageSize, (PP.page + 1) * PP.pageSize);
  const sum = rows.reduce((a, t) => a + (t.pnl_usdt || 0), 0);
  $("#pp-trade-count").innerHTML = `${rows.length} 笔 · 合计 <span class="${cls(sum)}">${ppSigned(sum)} USDT</span>`;
  $("#pp-trades").innerHTML = slice.length
    ? `<table><caption class="sr-only">已平仓模拟交易明细</caption><tr>
        <th class="left">币</th><th>方向</th><th>入场 UTC</th><th>平仓 UTC</th><th>入场价</th><th>出场价</th>
        <th>毛收益</th><th>资金费</th><th>成本</th><th>净收益(5x)</th><th>盈亏 USDT</th><th>1x 盈亏</th><th class="left">出场</th>
      </tr>${slice.map(t => `<tr>
        <td class="left">${esc(t.symbol)}</td><td>${ppSide(t.side)}</td>
        <td>${ppTime(t.entry_ts)}</td><td>${ppTime(t.exit_ts)}</td>
        <td>${ppPrice(t.entry_price)}</td><td>${ppPrice(t.exit_price)}</td>
        <td class="${cls(t.gross_margin_ret)}">${ppPct(t.gross_margin_ret)}</td>
        <td class="${cls(t.funding_margin_ret)}">${ppPct(t.funding_margin_ret)}</td>
        <td class="neg">${ppPct(t.cost_margin_ret)}</td>
        <td class="${cls(t.net_margin_ret)}">${ppPct(t.net_margin_ret)}</td>
        <td class="${cls(t.pnl_usdt)}"><b>${ppSigned(t.pnl_usdt)}</b></td>
        <td class="${cls(t.pnl_1x_usdt)}">${ppSigned(t.pnl_1x_usdt)}</td>
        <td class="left">${t.liquidated ? `<span class="tag liq">${esc(t.exit_reason_zh)}</span>` : esc(t.exit_reason_zh)}</td>
      </tr>`).join("")}</table>`
    : `<div class="empty">没有符合条件的成交</div>`;
  $("#pp-pager").innerHTML = rows.length > PP.pageSize
    ? `<button class="btn ghost" id="pp-prev" ${PP.page === 0 ? "disabled" : ""} aria-label="上一页">上一页</button>
       <span>第 ${PP.page + 1} / ${pages} 页</span>
       <button class="btn ghost" id="pp-next" ${PP.page >= pages - 1 ? "disabled" : ""} aria-label="下一页">下一页</button>`
    : "";
  document.getElementById("pp-prev")?.addEventListener("click", () => { PP.page -= 1; ppRenderTrades(); });
  document.getElementById("pp-next")?.addEventListener("click", () => { PP.page += 1; ppRenderTrades(); });
}

/* ---------- 交易周报（「明细」最后一行左栏，对比表下面；样式在 qb.css 的「交易周报卡片」一节） ----------
   一周一张：按平仓日（UTC）周一到周日汇总已平仓净盈亏（5x），和每日盈亏点阵柱、点阵日历同一口径。
   默认显示最近一张已经收官的周报（上周）；‹ › 翻看别的周，最右边一张是本周（进行中）。
   报告日：收官的周取那周的周日，本周取今天（北京时间）。左上角写它的公历日期，中间写它的农历（毛笔字）。
   背景：t.alcy.cc 随机图（qb_ui.js 的直连函数），每周在本机记住一张；直连失败用服务器缓存的另一个 slot。
   电脑上卡片被拉到和按币统计一样高，卡片竖长时用竖图（mp），否则横图（pc）。
   农历月日用浏览器自带的 Intl 中国历；干支日按天数推，干支月按「节」推（2000–2099 年寿星公式加例外，
   范围外用太阳视黄经），不查表。 */
const PP_WK_GAN = "甲乙丙丁戊己庚辛壬癸";
const PP_WK_ZHI = "子丑寅卯辰巳午未申酉戌亥";
const PP_WK_DAY = 864e5;
const PP_WK_JIE_C = [5.4055, 3.87, 5.63, 4.81, 5.52, 5.678, 7.108, 7.5, 7.646, 8.318, 7.438, 7.18];
// 寿星公式公认的例外（节气时刻贴近午夜的那几年）
const PP_WK_JIE_FIX = {"2002-8": 1, "2016-7": 1, "2019-1": -1, "2089-11": 1};
/* 太阳视黄经（度）：Meeus《天文算法》第 25 章低精度公式，误差约 0.01°，折合时间十几分钟 */
function ppWkSunLon(jd) {
  const T = (jd - 2451545) / 36525;
  const rad = Math.PI / 180;
  const M = (357.52911 + 35999.05029 * T - 0.0001537 * T * T) * rad;
  const C = (1.914602 - 0.004817 * T - 0.000014 * T * T) * Math.sin(M)
    + (0.019993 - 0.000101 * T) * Math.sin(2 * M) + 0.000289 * Math.sin(3 * M);
  const om = (125.04 - 1934.136 * T) * rad;
  const lon = 280.46646 + 36000.76983 * T + 0.0003032 * T * T + C - 0.00569 - 0.00478 * Math.sin(om);
  return ((lon % 360) + 360) % 360;
}
/* 公历 y 年 m 月里的那个「节」（1 月小寒、2 月立春……12 月大雪）落在北京时间几号 */
function ppWkJieDay(y, m) {
  if (y >= 2000 && y <= 2099) {
    const Y = y % 100;
    return Math.floor(Y * 0.2422 + PP_WK_JIE_C[m - 1]) - Math.floor((m <= 2 ? Y - 1 : Y) / 4)
      + (PP_WK_JIE_FIX[`${y}-${m}`] || 0);
  }
  const target = (285 + 30 * (m - 1)) % 360;
  let jd = Date.UTC(y, m - 1, 6) / PP_WK_DAY + 2440587.5;
  for (let i = 0; i < 6; i++) {
    const d = (((target - ppWkSunLon(jd)) % 360) + 540) % 360 - 180;
    jd += d * 365.2422 / 360;
  }
  return new Date((jd - 2440587.5) * PP_WK_DAY + 8 * 3600e3).getUTCDate();
}
function ppWkGzName(i) { return PP_WK_GAN[i % 10] + PP_WK_ZHI[i % 12]; }
/* 干支：日从 1949-10-01（甲子日）数天数；月按节换，1900 年小寒到立春之间是丁丑月（六十甲子第 13 个） */
function ppWkGz(y, m, d) {
  const days = Math.round((Date.UTC(y, m - 1, d) - Date.UTC(1949, 9, 1)) / PP_WK_DAY);
  const n = (y - 1900) * 12 + (m - 1) - (d < ppWkJieDay(y, m) ? 1 : 0);
  return {day: ppWkGzName(((days % 60) + 60) % 60), month: ppWkGzName((((13 + n) % 60) + 60) % 60)};
}
const PP_WK_LUNAR_FMT = (() => {
  try {
    const f = new Intl.DateTimeFormat("zh-CN-u-ca-chinese", {timeZone: "UTC", year: "numeric", month: "long", day: "numeric"});
    return f.resolvedOptions().calendar === "chinese" ? f : null;
  } catch (e) {
    return null;
  }
})();
const PP_WK_NUM = "〇一二三四五六七八九十";
function ppWkLunarDay(n) {
  if (n === 10) return "初十";
  if (n === 20) return "二十";
  if (n === 30) return "三十";
  return (n < 10 ? "初" : n < 20 ? "十" : "廿") + PP_WK_NUM[n % 10];
}
/* 农历（yearName 丙午、month 九月/闰六月/腊月、day 数字）；浏览器不支持中国历时返回 null，卡片只写干支 */
function ppWkLunar(y, m, d) {
  if (!PP_WK_LUNAR_FMT) return null;
  const p = {};
  PP_WK_LUNAR_FMT.formatToParts(new Date(Date.UTC(y, m - 1, d, 12))).forEach(x => { p[x.type] = x.value; });
  const n = parseInt(p.day, 10);
  const day = n >= 1 && n <= 30 ? ppWkLunarDay(n) : String(p.day || "");
  return p.month && day ? {year: p.yearName || "", month: p.month, day} : null;
}
/* ISO 周（周一开始；含当周周四的那一年） */
function ppWkIsoWeek(ms) {
  const th = new Date(ms + (3 - ((new Date(ms).getUTCDay() + 6) % 7)) * PP_WK_DAY);
  const y = th.getUTCFullYear();
  return {y, w: Math.floor((th - Date.UTC(y, 0, 1)) / PP_WK_DAY / 7) + 1};
}

const PP_WK = {weeks: [], i: -1, key: "", img: {req: 0, ctl: null, key: "", kind: ""}};
const PP_WK_IMG_RE = /^https:\/\/t\.alcy\.cc\/pic\/(pc|mp)\/[\w.-]+\.(?:webp|jpe?g|png)$/;
const PP_WK_WEEKDAY = "日一二三四五六";
function ppWkMonday(dayMs) { return dayMs - ((new Date(dayMs).getUTCDay() + 6) % 7) * PP_WK_DAY; }
/* 按平仓日（UTC）分周：从第一笔平仓那周到本周，最多 52 周 */
function ppWkWeeks(d) {
  const by = new Map();
  let first = Infinity, last = ppWkMonday(qbDayMs(new Date().toISOString()));
  (d.trades || []).forEach(t => {
    const day = qbDayMs(t.exit_ts);
    if (isNaN(day)) return;
    const k = ppWkMonday(day);
    first = Math.min(first, k);
    last = Math.max(last, k);
    let w = by.get(k);
    if (!w) by.set(k, w = {pnl: 0, n: 0, win: 0, loss: 0, liq: 0});
    const p = Number(t.pnl_usdt) || 0;
    w.pnl += p;
    w.n += 1;
    if (p > 0) w.win += 1; else if (p < 0) w.loss += 1;
    if (t.liquidated) w.liq += 1;
  });
  if (!isFinite(first)) first = last;
  const out = [];
  const now = Date.now();
  for (let k = Math.max(first, last - 51 * 7 * PP_WK_DAY); k <= last; k += 7 * PP_WK_DAY) {
    const w = by.get(k) || {pnl: 0, n: 0, win: 0, loss: 0, liq: 0};
    const sun = k + 6 * PP_WK_DAY;
    out.push({...w, pnl: Math.round(w.pnl * 100) / 100, mon: k, sun, key: qbDayKey(k), live: now < sun + PP_WK_DAY});
  }
  return out;
}
function ppWkRender(d) {
  const card = document.getElementById("wk-card");
  if (!card) return;
  if (!(d.read || {}).as_of) {
    PP_WK.weeks = [];
    card.classList.add("wk-empty");
    card.querySelector(".wk-date").textContent = "";
    card.querySelector(".wk-sub").textContent = "";
    card.querySelector(".wk-bl").textContent = "暂无读数";
    return;
  }
  card.classList.remove("wk-empty");
  const weeks = ppWkWeeks(d);
  const keep = weeks.findIndex(w => w.key === PP_WK.key);  // 刷新后停在原来看的那一周
  PP_WK.weeks = weeks;
  const done = weeks.length > 1 && weeks[weeks.length - 1].live ? weeks.length - 2 : weeks.length - 1;
  PP_WK.i = keep >= 0 ? keep : Math.max(0, done);
  ppWkShow(false);
}
function ppWkMd(ms) {
  const t = new Date(ms);
  return `${String(t.getUTCMonth() + 1).padStart(2, "0")}.${String(t.getUTCDate()).padStart(2, "0")}`;
}
function ppWkShow(animate) {
  const card = document.getElementById("wk-card");
  const w = PP_WK.weeks[PP_WK.i];
  if (!card || !w) return;
  PP_WK.key = w.key;
  const q = s => card.querySelector(s);
  const bj = new Date(Date.now() + 8 * 3600e3);
  const today = Date.UTC(bj.getUTCFullYear(), bj.getUTCMonth(), bj.getUTCDate());
  const rd = w.live ? Math.min(w.sun, Math.max(w.mon, today)) : w.sun;
  const r = new Date(rd);
  const Y = r.getUTCFullYear(), M = r.getUTCMonth() + 1, D = r.getUTCDate();
  const lunar = ppWkLunar(Y, M, D);
  const gz = ppWkGz(Y, M, D);

  q(".wk-date").innerHTML = `${Y}.${ppWkMd(rd)}<small>周${PP_WK_WEEKDAY[r.getUTCDay()]}</small>`;
  q(".wk-sub").innerHTML = `第 ${ppWkIsoWeek(w.mon).w} 周 · `
    + (w.live ? `<span class="wk-live">进行中</span>` : `${ppWkMd(w.mon)} — ${ppWkMd(w.sun)}`);
  q(".wk-ly").textContent = lunar ? `${lunar.year}年 ${lunar.month}` : `${Y}年`;
  q(".wk-day").innerHTML = `${esc(lunar ? lunar.day : "")}<i class="wk-seal" aria-hidden="true">周报</i>`;
  q(".wk-gz").innerHTML = `<span>${esc(gz.month)}月</span><span>${esc(gz.day)}日</span>`;
  q(".wk-bl").innerHTML = w.n
    ? `平仓 <b>${w.n}</b> 笔<br>胜 <b class="pos">${w.win}</b> · 负 <b class="neg">${w.loss}</b>`
      + (w.liq ? ` · 强平 <b class="warn">${w.liq}</b>` : "")
    : (w.live ? "本周还没有平仓" : "这周没有平仓");

  // 点阵大小跟卡片宽度走（约内宽的 1/108），最多占底行的 58%
  const cap = Number((PP.data.account || {}).capital_usdt) || PP.capital;
  const text = ppMoney(w.pnl);
  const inner = q(".wk-in");
  const cs = getComputedStyle(inner);
  const iw = inner.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  q(".wk-pl-lbl").textContent = w.live ? "本周至今 · 5x" : "当周净盈亏 · 5x";
  q(".wk-pl").innerHTML = ppDots(text, w.pnl > 0 ? "pos" : w.pnl < 0 ? "neg" : "", qbDmFit(text, Math.max(90, iw * 0.58),
    {min: 2.4, max: Math.max(3, Math.min(5.6, iw / 108)), fill: 1}));
  q(".wk-pl-sub").innerHTML = `USDT · 收益 <b class="${cls(w.pnl)}">${ppPct(w.pnl / cap)}</b>`;

  const [prev, next] = card.querySelectorAll("[data-wk]");
  prev.disabled = PP_WK.i <= 0;
  next.disabled = PP_WK.i >= PP_WK.weeks.length - 1;

  // 卡片竖长用竖图，否则横图；页面藏着量不到尺寸时先按横图，下次重画再换
  const kind = card.clientHeight > card.clientWidth * 1.08 ? "mp" : "pc";
  if (PP_WK.img.key !== w.key || PP_WK.img.kind !== kind) ppWkImage(w.key, kind);
  if (animate && !QB_RM.matches) {
    [".wk-date", ".wk-sub", ".wk-mid", ".wk-bl", ".wk-br"].forEach((s, i) => {
      const el = q(s);
      if (el.animate) el.animate([{opacity: 0, filter: "blur(8px)", transform: "translateY(8px)"}, {opacity: 1, filter: "blur(0px)", transform: "none"}],
        {duration: 560, delay: i * 45, easing: "cubic-bezier(.23, 1, .32, 1)", fill: "backwards"});
    });
  }
}
function ppWkGo(step) {
  const i = Math.max(0, Math.min(PP_WK.weeks.length - 1, PP_WK.i + step));
  if (i === PP_WK.i) return;
  PP_WK.i = i;
  ppWkShow(true);
}
/* 背景图：每周按横图/竖图各在本机记住一张（最多记 16 条） */
function ppWkPicks() {
  try {
    const p = JSON.parse(localStorage.getItem("qb_wk_pick") || "{}");
    return p && typeof p === "object" ? p : {};
  } catch (e) {
    return {};
  }
}
function ppWkRemember(key, pick) {
  const p = ppWkPicks();
  p[key] = pick;
  const keys = Object.keys(p).sort();
  while (keys.length > 16) delete p[keys.shift()];
  try { localStorage.setItem("qb_wk_pick", JSON.stringify(p)); } catch (e) { /* 存不下就不记 */ }
}
function ppWkPickOk(pick, kind) {
  const m = PP_WK_IMG_RE.exec(pick || "");
  return !!m && m[1] === kind;
}
/* 亮度：按卡片同样的裁切（cover，水平居中、垂直 30%）缩成小图，算平均感知亮度 -> 0~1，越亮暗层越重 */
async function ppWkTone(url) {
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
  } catch (e) {
    return null;
  }
  try {
    const card = document.getElementById("wk-card");
    const cw = 48, ch = Math.max(8, Math.min(96, Math.round(48 * (card.clientHeight || 27) / (card.clientWidth || 48))));
    const c = document.createElement("canvas");
    c.width = cw;
    c.height = ch;
    const g = c.getContext("2d", {willReadFrequently: true});
    const s = Math.max(cw / img.naturalWidth, ch / img.naturalHeight);
    const dw = img.naturalWidth * s, dh = img.naturalHeight * s;
    g.drawImage(img, (cw - dw) / 2, (ch - dh) * 0.3, dw, dh);
    const px = g.getImageData(0, 0, cw, ch).data;
    let sum = 0;
    for (let i = 0; i < px.length; i += 4) sum += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
    return Math.max(0, Math.min(1, (sum / (px.length / 4) / 255 - 0.42) / 0.36));
  } catch (e) {
    return 0;
  }
}
async function ppWkImage(key, kind) {
  const st = PP_WK.img;
  st.key = key;
  st.kind = kind;
  const req = ++st.req;
  if (st.ctl) st.ctl.abort();
  const ctl = st.ctl = new AbortController();
  const slotKey = `${key}:${kind}`;
  const saved = ppWkPicks()[slotKey];
  // 直连（先试本机记住的那张）和服务器那条赛跑，谁先拿到图用谁；服务器缓存的 4 张里挑一张和背景不同的
  const got = await qbWpFetch(kind, ctl.signal, {pick: ppWkPickOk(saved, kind) ? saved : null,
    slot: (qbWpSlot() + 1 + PP_WK.i % 3) % 4});
  if (req !== st.req) return;
  if (!got) { ppWkSetImg(null, 0); return; }
  const url = URL.createObjectURL(got.blob);
  const k = await ppWkTone(url);
  if (req !== st.req || k === null) {
    URL.revokeObjectURL(url);
    if (req === st.req) ppWkSetImg(null, 0);
    return;
  }
  if (ppWkPickOk(got.pick, kind)) ppWkRemember(slotKey, got.pick);
  ppWkSetImg(url, k);
}
/* 换图：新的一层模糊渐入盖上去，播完再拿掉旧的；取不到图时回到普通玻璃卡片 */
function ppWkSetImg(url, k) {
  const card = document.getElementById("wk-card");
  if (!card) { if (url) URL.revokeObjectURL(url); return; }
  const host = card.querySelector(".wk-imgs");
  const old = [...host.children];
  const drop = () => old.forEach(x => { URL.revokeObjectURL(x.dataset.url); x.remove(); });
  if (!url) { drop(); card.classList.remove("wk-has-img"); return; }
  card.style.setProperty("--wk-k", k.toFixed(3));
  const layer = document.createElement("i");
  layer.dataset.url = url;
  layer.style.backgroundImage = `url("${url}")`;
  host.append(layer);
  card.classList.add("wk-has-img");
  if (QB_RM.matches || !layer.animate) { drop(); return; }
  const fine = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
  const a = layer.animate(fine
    ? [{opacity: 0, filter: "blur(16px)", transform: "scale(1.08)"}, {opacity: 1, filter: "blur(0px)", transform: "scale(1)"}]
    : [{opacity: 0, transform: "scale(1.05)"}, {opacity: 1, transform: "scale(1)"}],
  {duration: 900, easing: "cubic-bezier(.23, 1, .32, 1)"});
  a.finished.then(drop, drop);
}

function ppRenderCompare(d, m5, m1) {
  const ins = d.in_sample || {};
  const row = (label, a, b, c) => `<tr><td class="left">${esc(label)}</td><td>${a}</td><td>${b}</td><td>${c}</td></tr>`;
  $("#pp-compare").innerHTML = `<table><caption class="sr-only">5x 与 1x 及历史回测对比</caption>
    <tr><th class="left">指标</th><th>模拟 5x</th><th>模拟 1x</th><th>历史回测 5x</th></tr>
    ${row("笔数", esc(String(m5.n ?? "-")), esc(String(m1.n ?? "-")), esc(String(ins.n_events ?? "-")))}
    ${row("每天信号数", ppNum(ins.forward_events_per_day, 2), ppNum(ins.forward_events_per_day, 2), ppNum(ins.events_per_day, 2))}
    ${row("每笔平均（占保证金）", ppPct(m5.mean), ppPct(m1.mean), ppPct(ins.avg_net_margin_ret))}
    ${row("每笔中位", ppPct(m5.median), ppPct(m1.median), ppPct(ins.median_net_margin_ret))}
    ${row("胜率", ppPctPlain(m5.positive_rate), ppPctPlain(m1.positive_rate), ppPctPlain(ins.positive_rate))}
    ${row("单笔夏普", ppNum(m5.per_event_sr), ppNum(m1.per_event_sr), ppNum(ins.per_event_sr))}
    ${row("t 值（逐笔，未考虑扎堆）", ppNum(m5.t, 2), ppNum(m1.t, 2), "-")}
    ${row("盈亏比", ppNum(m5.profit_factor, 2), ppNum(m1.profit_factor, 2), "-")}
    ${row("强平率", m5.n ? ppPctPlain((m5.liquidations || 0) / m5.n) : "-", "-", ppPctPlain(ins.liquidation_rate))}
    ${row("最好 3 天占净利", ppPctPlain(m5.top3_days_share), ppPctPlain(m1.top3_days_share), "-")}
    ${row("DSR（中途读数，非判决）", ppNum((m5.dsr_interim || {}).dsr), ppNum((m1.dsr_interim || {}).dsr), "-")}
  </table>
  <div class="paper-note">t 值把每笔当独立样本；信号常在同几天扎堆，真实把握比 t 值显示的低。协议唯一的判决在终读做一次。</div>`;
}

function ppRenderSymbols(d) {
  const rows = d.per_symbol || [];
  $("#pp-symbols").innerHTML = rows.length
    ? `<table><caption class="sr-only">按币统计</caption><tr><th class="left">币</th><th>笔数</th><th>盈亏 USDT（5x）</th><th>强平</th></tr>
      ${rows.map(r => `<tr><td class="left">${esc(r.symbol)}</td><td>${esc(String(r.n))}</td>
        <td class="${cls(r.pnl_usdt)}">${ppSigned(r.pnl_usdt)}</td><td>${r.liquidations ? `<span class="tag liq">${esc(String(r.liquidations))}</span>` : "0"}</td></tr>`).join("")}
      </table>`
    : `<div class="empty">暂无</div>`;
}

function ppRenderMeta(d) {
  const read = d.read || {};
  const led = d.ledger || {};
  const data = d.data || {};
  const acct = d.account || {};
  const reasons = Object.entries(d.exit_reasons || {}).map(([k, v]) => `${esc(k)} ${esc(String(v))}`).join("，");
  const mem = d.membership || {};
  const strat = d.strategy || {};
  const verdict = led.verdict
    ? `判决：<b>${esc(led.verdict.verdict)}</b>（${esc((led.verdict.reasons || []).join("；") || "无阻断")}）`
    : "判决：尚未做（终读最早 2027-03-22，由服务器定时任务在数据覆盖完整后自动完成）";
  $("#pp-meta").innerHTML = [
    `<b>读数</b>：${ppBadge(d.status)}${read.as_of
      ? `第 ${esc(String((read.index ?? 0) + 1))} 次读数 · 数据截至 ${ppTime(read.as_of)} UTC`
        + (read.data_age_hours == null ? "" : `（${fmt(read.data_age_hours, 0)} 小时前）`)
      : esc((d.errors || []).join("；") || "还没有成功的读数")}`,
    mem.start ? `成员窗口：${ppTime(mem.start)} ~ ${ppTime(mem.end)} UTC${mem.rule ? `（${esc(mem.rule)}）` : ""}` : "",
    (d.semantics || {}).label ? esc(d.semantics.label) : "",
    strat.rule_summary ? `规则：${esc(strat.rule_summary)}` : "",
    verdict,
    `纸面账本：${esc(String(led.entries ?? "-"))} 条，读取 ${esc(String(led.reads ?? "-"))} 次（成功 ${esc(String(led.results ?? "-"))}，失败 ${esc(String(led.failures ?? "-"))}），哈希链${led.chain_ok ? "校验通过" : "未通过"}，tip ${esc(String(led.tip || "").slice(0, 16))}`,
    read.artifact ? `读数制品：${esc(read.artifact)}（sha256 ${esc(String(read.artifact_sha256 || "").slice(0, 16))}，写于 ${ppTime(read.written_at)} UTC）` : "",
    read.code_commit ? `代码：${esc(String(read.code_commit).slice(0, 12))}（${esc(read.code_source || "-")}）` : "",
    data.metrics_panel_end ? `数据覆盖：Binance 指标到 ${ppTime(data.metrics_panel_end)}，OKX 最短到 ${ppTime(data.min_horizon)}，最长到 ${ppTime(data.max_horizon)}` : "",
    (data.problems || []).length ? `数据问题：${esc(data.problems.join("；"))}` : "",
    reasons ? `出场方式：${reasons}` : "",
    acct.note ? `口径：${esc(acct.note)}` : "",
  ].filter(Boolean).join("<br>");
}

loaders["paper"] = loadPaperTrading;
// 宽度变化（含跨过 760px 断点）后按新尺寸重画首屏点阵
qbOnResize(() => {
  if (!PP.data || !(PP.data.read || {}).as_of) return;
  ppRenderTop(PP.data);
  ppRenderDots(PP.data);
  if (PP_WK.weeks.length) ppWkShow(false);  // 周报的点阵大小、横图/竖图跟着卡片尺寸走
});
// 交易周报的 ‹ ›
document.getElementById("wk-card")?.addEventListener("click", e => {
  const b = e.target instanceof Element ? e.target.closest("[data-wk]") : null;
  if (b && !b.disabled) ppWkGo(Number(b.dataset.wk));
});
// 「共 N 笔 · 可筛选 ↓」滚到下方明细；不改地址栏，免得刷新后丢掉 #paper
document.getElementById("pp-recent-note")?.addEventListener("click", e => {
  e.preventDefault();
  document.getElementById("pp-trades")?.closest(".panel")?.scrollIntoView({behavior: "smooth", block: "start"});
});
// 两个 "⟳"（电脑在顶栏、手机在标题行）都只是重新拉一次接口
document.querySelectorAll("[data-pp-refresh]").forEach(b => b.addEventListener("click", loadPaperTrading));
document.getElementById("pp-filter")?.addEventListener("click", e => {
  const btn = e.target.closest("button"); if (!btn) return;
  PP.filter = btn.dataset.v;
  PP.page = 0;
  ppSetPressed("#pp-filter", PP.filter);
  ppRenderTrades();
});
document.getElementById("pp-symbol")?.addEventListener("click", e => ppSymOpen(e.currentTarget));
