/* ============================================================
 * api.js — 全局工具与基础设施(所有模块共享)
 *   工具: $/fmt/pct/cls/esc/ACT_CLS/api/chart/GRID/AXIS/calcMA
 *   跳转: gotoChart/symCell(被各页面引用)
 *   页签切换 / 自动刷新 / loaders 注册表(各页面文件填充)
 *   数据源健康徽章
 * 依赖: echarts.min.js(全局)
 * 注意: 全局变量模式(非 ES module), 文件按顺序加载, api.js 必须最先
 * ============================================================ */

/* ---------- 公网只读入口: 服务器返回的公网版首页把 data-qb-access 换成 public ---------- */
const QB_PUBLIC = document.documentElement.dataset.qbAccess === "public";

/* ---------- 通用工具 ---------- */
const $ = s => document.querySelector(s);
const fmt = (v, d=2) => v==null||isNaN(v) ? "-" : Number(v).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const pct = v => v==null||isNaN(v) ? "-" : (v>=0?"+":"") + (v*100).toFixed(2) + "%";
const cls = v => v>0 ? "pos" : v<0 ? "neg" : "";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ACT_CLS = {"短线关注":"b-short","中线跟踪":"b-mid","观望":"b-wait","回避":"b-avoid"};

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.statusText);
  return r.json();
}

/* ---------- 调色板: ECharts option 里的颜色必须是字面值(canvas 不认 CSS 变量) ---------- */
const QB_C = {
  text: "#e9eef6", muted: "#a3adbf",
  green: "#5ef08f", red: "#ff7a7a", cyan: "#7ee7ff", blue: "#7ab8ff", amber: "#ffd166",
  line: "rgba(255,255,255,.14)", grid: "rgba(255,255,255,.06)",
};

/* ---------- ECharts 实例池(主题 qb 由 qb_ui.js 注册) ---------- */
const charts = {};
function chart(id) {
  if (!charts[id]) {
    charts[id] = echarts.init(document.getElementById(id), "qb", {renderer: "canvas"});
    window.addEventListener("resize", () => charts[id].resize());
  }
  return charts[id];
}
const GRID = {left: 60, right: 20, top: 30, bottom: 40};
const AXIS = {axisLine:{lineStyle:{color:QB_C.line}}, axisLabel:{color:QB_C.muted}, splitLine:{lineStyle:{color:QB_C.grid}}};

/* ---------- 移动平均(供 chart.js / drawer.js 复用) ---------- */
function calcMA(closes, n) {
  const out = [];
  for (let i = 0; i < closes.length; i++) {
    if (i < n - 1) { out.push(null); continue; }
    let s = 0;
    for (let j = i - n + 1; j <= i; j++) s += closes[j];
    out.push(+(s / n).toFixed(2));
  }
  return out;
}

/* ---------- 页签切换(两级: 一级分组 + 二级子页) ---------- */
// loaders 注册表: 各页面文件把自己挂进来(loadCockpit/loadOverview/...),
// 切页时按需调用。在此预声明, 各页面文件赋值。
const loaders = {};
// 一级分组 -> 二级子页 [{page, label}], 首个为默认显示
const GROUPS = {
  today:    [{page: "cockpit", label: "驾驶舱"}, {page: "screen", label: "选股"}, {page: "holdings", label: "持仓"}, {page: "ai", label: "AI复核"}],
  paper:    [{page: "paper", label: "M1 模拟盘"}],
  research: [{page: "track", label: "榜单追踪"}, {page: "backtest", label: "回测报告"}],
  market:   [{page: "crypto-radar", label: "启动雷达"}, {page: "crypto-market-structure", label: "市场结构"}, {page: "chart", label: "行情图表"}, {page: "overview", label: "账户总览"}, {page: "orders", label: "订单/事件"}],
  system:   [{page: "tasks", label: "任务中心"}, {page: "crypto-data", label: "Crypto数据"}, {page: "perp", label: "OKX Demo"}],
};
let _curGroup = "today", _curPage = "cockpit";

function _renderSubnav(group) {
  const sub = document.getElementById("subnav");
  const wrap = document.getElementById("subnav-wrap");
  const subs = GROUPS[group] || [];
  if (subs.length <= 1) { wrap.style.display = "none"; sub.innerHTML = ""; return; }
  wrap.style.display = "block";
  sub.innerHTML = subs.map((s, i) =>
    `<button data-page="${s.page}" class="${i === 0 ? "on" : ""}">${esc(s.label)}</button>`).join("");
}
function _showPage(page) {
  _curPage = page;
  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  const el = document.getElementById("page-" + page);
  if (el) el.classList.add("active");
  loaders[page]?.();
  Object.values(charts).forEach(c => c.resize());
}
// 一级 nav 点击
document.getElementById("nav").addEventListener("click", e => {
  const btn = e.target.closest("button"); if (!btn) return;
  const group = btn.dataset.group;
  if (!group) return;
  _curGroup = group;
  document.querySelectorAll("#nav button").forEach(b => b.classList.toggle("active", b===btn));
  _renderSubnav(group);
  _showPage(GROUPS[group][0].page);
});
// 二级 subnav 点击
document.getElementById("subnav").addEventListener("click", e => {
  const btn = e.target.closest("button"); if (!btn) return;
  document.querySelectorAll("#subnav button").forEach(b => b.classList.toggle("on", b===btn));
  _showPage(btn.dataset.page);
});
// 初始化: 渲染今日决策的子导航(驾驶舱已 active); 公网版只有模拟交易一组
_renderSubnav(QB_PUBLIC ? "paper" : "today");

/* ---------- 深链接: /#paper 直接打开对应分组(手机"添加到主屏幕"可直达) ---------- */
function _openGroup(group, page) {
  _curGroup = group;
  document.querySelectorAll("#nav button").forEach(b => b.classList.toggle("active", b.dataset.group === group));
  _renderSubnav(group);
  const target = page || GROUPS[group][0].page;
  document.querySelectorAll("#subnav button").forEach(b => b.classList.toggle("on", b.dataset.page === target));
  _showPage(target);
}
document.getElementById("nav").addEventListener("click", e => {
  const btn = e.target.closest("button");
  if (btn && btn.dataset.group) history.replaceState(null, "", "#" + btn.dataset.group);
});
// defer 脚本全部执行完才触发 DOMContentLoaded, 此时各页面 loader 都已注册
document.addEventListener("DOMContentLoaded", () => {
  if (QB_PUBLIC) { _openGroup("paper"); return; }
  const key = decodeURIComponent((location.hash || "").replace(/^#/, ""));
  if (!key || key === "today") return;
  if (GROUPS[key]) { _openGroup(key); return; }
  const group = Object.keys(GROUPS).find(g => GROUPS[g].some(s => s.page === key));
  if (group) _openGroup(group, key);
});

/* ---------- 数据源健康徽章 ---------- */
const HEALTH_COLORS = {green:QB_C.green, yellow:QB_C.amber, red:QB_C.red};
async function loadHealthBadge() {
  try {
    const h = await api("/api/health");
    const lvl = h.level || "unknown";
    const badge = $("#health-badge");
    badge.style.color = HEALTH_COLORS[lvl] || "var(--muted)";
    badge.style.borderColor = HEALTH_COLORS[lvl] || QB_C.line;
    badge.textContent = (lvl === "green" ? "✓ " : lvl === "yellow" ? "⚠ " : "✗ ") + (h.note || lvl);
    badge.title = `更新于 ${h.updated_at||""}\n点击查看各源明细`;
    badge._health = h;
  } catch (e) { $("#health-badge").textContent = "·"; }
}
$("#health-badge").onclick = () => {
  const h = $("#health-badge")._health;
  if (!h || !h.sources) { loadHealthBadge(); return; }
  const rows = Object.entries(h.sources).map(([src, s]) => {
    const dot = s.status === "ok" ? "✓" : s.status === "fail" ? "✗" : s.status === "stale" ? "◐" : "?";
    const col = s.status === "ok" ? "var(--pos)" : s.status === "fail" ? "var(--neg)" : "var(--muted)";
    const ts = (s.last_ok || s.last_fail || "无记录");
    const err = s.last_error ? ` — ${esc(s.last_error)}` : "";
    return `<tr><td class="left">${esc(src)}</td><td style="color:${col}">${dot} ${esc(s.status)}</td><td class="left" style="color:var(--muted)">${esc(ts)}${err}</td></tr>`;
  }).join("");
  // 用 alert 风格的简单浮层
  let panel = document.getElementById("health-detail");
  if (!panel) {
    panel = document.createElement("div");
    panel.id = "health-detail";
    panel.className = "qb-float";
    document.body.appendChild(panel);
  }
  panel.innerHTML = `<div class="row-between" style="margin-bottom:10px">
      <b style="color:${HEALTH_COLORS[h.level]}">数据源健康 · ${esc(h.level)}</b>
      <button class="btn ghost" style="padding:2px 8px" onclick="document.getElementById('health-detail').remove()">×</button>
    </div>
    <div class="hint" style="margin-bottom:8px">${esc(h.note)} · 更新于 ${esc(h.updated_at||"")}</div>
    <table style="font-size:12px"><tr><th class="left">数据源</th><th>状态</th><th class="left">最近时间/错误</th></tr>${rows}</table>`;
};

/* ---------- 顶部提醒条(自动运行/止损/数据源/该跑未跑) ---------- */
// 合并多个来源, 按优先级显示最高的一条; 无异常则隐藏
async function loadAlertBar() {
  const bar = document.getElementById("alert-bar");
  if (!bar) return;
  const alerts = [];  // {level: info|warn|err|ok, text, action}
  try {
    // 1. 启动器每日数据准备状态（只含PIT/事件快照）
    const st = await api("/api/auto-run/status");
    if (st.running && st.current && st.current.length) {
      const labels = st.current.map(k => k);
      alerts.push({level: "info", text: `🔄 每日数据准备中: ${labels.join("、")}（后台执行，可继续浏览）`});
    } else if (st.triggered && st.triggered.length) {
      if (st.failed && st.failed.length) {
        alerts.push({level: "err", text: `❌ 每日数据准备失败: ${st.failed.join("、")}，请到「系统」手动重试`});
      } else if (st.done && st.done.length) {
        alerts.push({level: "ok", text: `✓ 今日数据准备已完成: ${st.done.join("、")}`});
      }
    }
  } catch (e) {}
  try {
    // 2. 持仓止损破位
    const hd = await api("/api/holdings");
    if (hd.broken_stops > 0) {
      alerts.push({level: "err", text: `⚠ ${hd.broken_stops} 只持仓跌破止损价！点击查看`, action: "holdings"});
    }
  } catch (e) {}
  try {
    // 3. 数据源异常
    const h = await api("/api/health");
    if (h.level === "red") {
      alerts.push({level: "err", text: `⚠ 数据源严重异常(${h.note})，榜单可能不可信`, action: "health"});
    } else if (h.level === "yellow") {
      alerts.push({level: "warn", text: `⚠ 部分数据源异常(${h.note})`, action: "health"});
    }
  } catch (e) {}

  // 渲染: 按优先级 err > warn > info > ok
  const prio = {err: 0, warn: 1, info: 2, ok: 3};
  alerts.sort((a, b) => (prio[a.level] ?? 9) - (prio[b.level] ?? 9));
  if (!alerts.length) { bar.style.display = "none"; return; }
  const a = alerts[0];
  const colors = {err: QB_C.red, warn: QB_C.amber, info: QB_C.blue, ok: QB_C.green};
  bar.style.display = "block";
  bar.style.color = colors[a.level];
  bar.style.borderColor = colors[a.level];
  bar.innerHTML = a.text + (alerts.length > 1 ? ` <span style="color:var(--muted);font-size:11px">（还有${alerts.length-1}条）</span>` : "");
}
