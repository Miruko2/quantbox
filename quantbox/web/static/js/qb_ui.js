/* ============================================================
 * qb_ui.js — 主题助手（毛玻璃 + 点阵）
 *   5x7 点阵字库与 qbDm()、SVG 发光滤镜、KPI 大数字自动点阵化、ECharts 主题 "qb"、
 *   壁纸控制 qbWallpaper()、qbOnResize() 防抖；动效（启动揭幕 qbPageReady()、卡片模糊渐入、3D 跟手倾斜、
 *   分段滑块 .seg.qb-slide、弹出窗口 qbPopOpen()/qbPopClose()）。
 *   网络请求只有壁纸：直连 t.alcy.cc 取随机图，取不到时 GET /api/wallpaper；不注册 loaders，不改任何页面的数据逻辑。
 * 依赖: api.js（esc、QB_C）、echarts.min.js（可缺省）
 * 注意: 全局变量模式（非 ES module），紧跟 api.js 加载；顶层名字一律带 qb/QB 前缀。
 * ============================================================ */

/* ---------- 5x7 点阵字库（0-9 + - . , %） ---------- */
const QB_FONT = {
  "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
  "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
  "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
  "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
  "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
  "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
  "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
  "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
  "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
  "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
  "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
  "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
  ".": ["00", "00", "00", "00", "00", "11", "11"],
  ",": ["00", "00", "00", "00", "11", "01", "10"],
  "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
};
const QB_OFF = "rgba(160,174,200,.14)";
const QB_MQ = window.matchMedia("(max-width: 760px)");

function qbF(v) { return (Math.round(v * 10) / 10).toString(); }

/* 文字 -> 5x7 点阵 SVG 字符串；字库外字符返回 null（调用方保留原文字） */
function qbDm(text, o) {
  const s = String(text ?? "");
  const pitch = o.pitch, r = o.r;
  if (!s.length) return null;
  const cols = [];
  for (let i = 0; i < s.length; i++) {
    const pat = QB_FONT[s[i]];
    if (!pat) return null;
    for (let c = 0; c < pat[0].length; c++) cols.push(pat.map(row => row[c] === "1"));
    if (i < s.length - 1) cols.push(null);
  }
  const lit = [], dim = [];
  const rOff = (r * 0.7).toFixed(2);
  cols.forEach((col, ci) => {
    for (let ri = 0; ri < 7; ri++) {
      const cx = qbF(ci * pitch + pitch / 2), cy = qbF(ri * pitch + pitch / 2);
      if (col && col[ri]) lit.push(`<circle cx="${cx}" cy="${cy}" r="${r}"/>`);
      else dim.push(`<circle cx="${cx}" cy="${cy}" r="${rOff}"/>`);
    }
  });
  const w = cols.length * pitch, h = 7 * pitch;
  return `<svg class="dm" width="${Math.round(w)}" height="${Math.round(h)}" viewBox="0 0 ${qbF(w)} ${qbF(h)}" aria-hidden="true" focusable="false">`
    + `<g fill="${QB_OFF}">${dim.join("")}</g>`
    + `<g fill="${esc(o.color)}" filter="url(#${esc(o.glow)})">${lit.join("")}</g></svg>`;
}

/* ---------- 发光滤镜：启动时注入一次隐藏的 <svg><defs> ---------- */
(function qbInjectDefs() {
  if (document.getElementById("qb-defs")) return;
  const glow = (id, sd) => `<filter id="${id}" x="-50%" y="-50%" width="200%" height="200%">`
    + `<feGaussianBlur stdDeviation="${sd}" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>`;
  const holder = document.createElement("div");
  holder.innerHTML = `<svg id="qb-defs" width="0" height="0" style="position:absolute" aria-hidden="true" focusable="false"><defs>`
    + glow("glowG", 1.6) + glow("glowR", 1.4) + glow("glowC", 2.2) + glow("glowW", 1.0) + glow("glowA", 1.2)
    // 毛边（交易周报卡片的小印章用）
    + `<filter id="qbRough" x="-10%" y="-10%" width="120%" height="120%">`
    + `<feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="2" seed="4" result="n"/>`
    + `<feDisplacementMap in="SourceGraphic" in2="n" scale="2.4" xChannelSelector="R" yChannelSelector="G"/></filter>`
    + `</defs></svg>`;
  document.body.prepend(holder.firstChild);
})();

/* 计算颜色 -> 最近的调色板发光滤镜（绿 G、红 R、琥珀 A、青/蓝 C、白 W） */
const QB_GLOWS = [
  [[94, 240, 143], "glowG"], [[255, 122, 122], "glowR"], [[255, 209, 102], "glowA"],
  [[126, 231, 255], "glowC"], [[122, 184, 255], "glowC"], [[233, 238, 246], "glowW"],
];
function qbGlowFor(color) {
  const m = String(color).match(/rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)/);
  if (!m) return "glowW";
  const rgb = [Number(m[1]), Number(m[2]), Number(m[3])];
  let best = "glowW", bestD = Infinity;
  QB_GLOWS.forEach(([p, id]) => {
    const d = (p[0] - rgb[0]) ** 2 + (p[1] - rgb[1]) ** 2 + (p[2] - rgb[2]) ** 2;
    if (d < bestD) { bestD = d; best = id; }
  });
  return best;
}

/* ---------- KPI 大数字自动点阵化（.cards > .card > .value） ---------- */
const QB_NUM_RE = /^[+\-]?[\d,]*\.?\d+%?/;
/* 点阵尺寸（照 v3 效果图）：hero 是模拟交易页的净利润大数字，其余是各页头部 KPI */
function qbDmSize(hero) {
  const phone = QB_MQ.matches;
  if (hero) return phone ? {pitch: 6.6, r: 2.45} : {pitch: 9.6, r: 3.6};
  return phone ? {pitch: 3.3, r: 1.15} : {pitch: 3.5, r: 1.25};
}
function qbIsHero() { return false; }  // 各页 .cards 里没有英雄卡；模拟交易页的大数字由 paper.js 直接画
/* 让点阵文字大约占 width 的 fill 比例：pitch 夹在 [min, max] 之间，点半径按 v3 的比例（r = 0.375 × pitch） */
function qbDmFit(text, width, o) {
  let cols = -1;
  for (const ch of String(text ?? "")) {
    const pat = QB_FONT[ch];
    if (!pat) return {pitch: o.max, r: Math.round(o.max * 37.5) / 100};
    cols += pat[0].length + 1;
  }
  const pitch = Math.max(o.min, Math.min(o.max, (width * (o.fill || 0.8)) / Math.max(1, cols)));
  return {pitch: Math.round(pitch * 100) / 100, r: Math.round(pitch * 37.5) / 100};
}
function qbDotifyValue(valueEl) {
  if (valueEl.dataset.qbDm) return;
  valueEl.dataset.qbDm = "1";
  const walker = document.createTreeWalker(valueEl, NodeFilter.SHOW_TEXT);
  let node = walker.nextNode();
  while (node && !node.nodeValue.trim()) node = walker.nextNode();
  if (!node) return;
  const text = node.nodeValue;
  const lead = text.match(/^\s*/)[0];
  const rest = text.slice(lead.length);
  const m = rest.match(QB_NUM_RE);
  if (!m || m[0].length > 12) return;
  const after = rest.slice(m[0].length);
  if (/^[\w\-:/.]/.test(after)) return;  // 日期、时间、比值之类不是单个数字
  const host = node.parentElement;
  const color = getComputedStyle(host).color;
  const glow = qbGlowFor(color);
  const hero = qbIsHero(valueEl);
  const svg = qbDm(m[0], {...qbDmSize(hero), color, glow});
  if (!svg) return;
  const wrap = document.createElement("span");
  wrap.className = "qb-dmv";
  wrap.dataset.qbText = m[0];
  wrap.dataset.qbColor = color;
  wrap.dataset.qbGlow = glow;
  if (hero) wrap.dataset.qbHero = "1";
  wrap.innerHTML = svg + `<span class="sr-only">${esc(m[0])}</span>`;
  host.insertBefore(wrap, node);
  node.nodeValue = after;
}
function qbDotifyCards(container) {
  container.querySelectorAll(":scope > .card > .value").forEach(qbDotifyValue);
}
/* 跨过 760px 断点时按新尺寸重画已点阵化的数字 */
function qbRedotAll() {
  document.querySelectorAll(".qb-dmv").forEach(w => {
    const svg = qbDm(w.dataset.qbText, {...qbDmSize(w.dataset.qbHero === "1"), color: w.dataset.qbColor, glow: w.dataset.qbGlow});
    if (svg) w.innerHTML = svg + `<span class="sr-only">${esc(w.dataset.qbText)}</span>`;
  });
}
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".cards").forEach(c => {
    qbDotifyCards(c);
    new MutationObserver(() => qbDotifyCards(c)).observe(c, {childList: true});
  });
});

/* ---------- ECharts 主题 qb（chart() 用它初始化） ---------- */
if (window.echarts) {
  const axis = {
    axisLine: {lineStyle: {color: QB_C.line}},
    axisTick: {lineStyle: {color: QB_C.line}},
    axisLabel: {color: QB_C.muted},
    splitLine: {lineStyle: {color: QB_C.grid}},
    splitArea: {show: false},
  };
  echarts.registerTheme("qb", {
    backgroundColor: "transparent",
    color: [QB_C.cyan, QB_C.green, QB_C.amber, QB_C.red, "#b48cff", QB_C.blue],
    textStyle: {color: QB_C.muted},
    title: {textStyle: {color: QB_C.text}, subtextStyle: {color: QB_C.muted}},
    legend: {textStyle: {color: QB_C.muted}},
    categoryAxis: axis, valueAxis: axis, timeAxis: axis, logAxis: axis,
    tooltip: {
      backgroundColor: "rgba(12,16,26,.9)", borderColor: "rgba(255,255,255,.18)", borderWidth: 1,
      textStyle: {color: QB_C.text},
      extraCssText: "border-radius:10px;backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);box-shadow:0 8px 24px rgba(0,0,0,.45)",
    },
    dataZoom: {
      backgroundColor: "rgba(255,255,255,.04)", borderColor: QB_C.line,
      fillerColor: "rgba(126,231,255,.16)", handleColor: QB_C.cyan,
      dataBackgroundColor: "rgba(126,231,255,.25)", textStyle: {color: QB_C.muted},
    },
  });
}

/* ---------- 点阵图元（模拟交易页的资金曲线、每日盈亏、日历） ---------- */
const QB_DAY_MS = 86400000;
function qbMs(t) {  // "2026-08-23 00:00:00" / ISO / "2026-08-23" 都按 UTC 解析
  const s = String(t ?? "").replace(" ", "T").slice(0, 19);
  return Date.parse(s.length <= 10 ? s + "T00:00:00Z" : s + "Z");
}
function qbDayKey(ms) { return new Date(ms).toISOString().slice(0, 10); }
function qbDayMs(t) { return qbMs(String(t ?? "").slice(0, 10)); }
function qbSvg(w, h, body) {
  return `<svg width="100%" viewBox="0 0 ${qbF(w)} ${qbF(h)}" style="max-width:${Math.round(w)}px;display:block" `
    + `aria-hidden="true" focusable="false">${body}</svg>`;
}

/* 资金曲线点阵：t0 到 t1 之间均匀取 cols 个时刻，每列从下往上点亮到当时的权益高度 */
function qbDotArea(curve, o) {
  const pts = (curve || []).map(p => [qbMs(p.t), Number(p.equity_5x)]).filter(p => !isNaN(p[0]) && !isNaN(p[1]));
  const t0 = qbMs(o.t0), t1 = qbMs(o.t1);
  if (!pts.length || isNaN(t0) || isNaN(t1) || t1 <= t0) return null;
  const cols = o.cols, rows = o.rows, pitch = o.pitch, r = o.r;
  const vals = [];
  let j = 0, cur = pts[0][1];
  for (let i = 0; i < cols; i++) {
    const t = t0 + (t1 - t0) * (i / (cols - 1));
    while (j < pts.length && pts[j][0] <= t) { cur = pts[j][1]; j++; }
    vals.push(cur);
  }
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const span = (hi - lo) || 1;
  const dim = [], body = [], top = [];
  vals.forEach((v, i) => {
    const hgt = 1 + Math.round((v - lo) / span * (rows - 2));
    for (let rr = 0; rr < rows; rr++) {
      const level = rows - rr;
      const cx = qbF(i * pitch + pitch / 2), cy = qbF(rr * pitch + pitch / 2);
      if (level === hgt) top.push(`<circle cx="${cx}" cy="${cy}" r="${r}"/>`);
      else if (level < hgt) body.push(`<circle cx="${cx}" cy="${cy}" r="${(r * 0.92).toFixed(2)}" fill-opacity="${(0.16 + 0.6 * level / hgt).toFixed(2)}"/>`);
      else dim.push(`<circle cx="${cx}" cy="${cy}" r="${(r * 0.6).toFixed(2)}"/>`);
    }
  });
  const svg = qbSvg(cols * pitch, rows * pitch,
    `<g fill="${QB_OFF}">${dim.join("")}</g><g fill="${QB_C.cyan}">${body.join("")}</g>`
    + `<g fill="#d9fbff" filter="url(#glowC)">${top.join("")}</g>`);
  return {svg, lo, hi};
}

/* 每日盈亏点阵柱：每点 = unit USDT（向上取整），盈利向上 up 格、亏损向下 down 格；放不下时只画最近 maxCols 天 */
function qbDotBars(daily, o) {
  const by = {};
  (daily || []).forEach(x => { by[String(x.date).slice(0, 10)] = x; });
  let d0 = qbDayMs(o.d0);
  const d1 = qbDayMs(o.d1);
  if (isNaN(d0) || isNaN(d1) || d1 < d0 || !(o.unit > 0)) return null;
  if (o.maxCols && (d1 - d0) / QB_DAY_MS + 1 > o.maxCols) d0 = d1 - (o.maxCols - 1) * QB_DAY_MS;
  const up = o.up, down = o.down, pitch = o.pitch, r = o.r;
  const dim = [], g = [], rd = [], base = [];
  let ci = 0;
  for (let t = d0; t <= d1; t += QB_DAY_MS, ci++) {
    const rec = by[qbDayKey(t)];
    const p = rec ? Number(rec.pnl_5x_usdt) || 0 : 0;
    const nUp = p > 0 ? Math.min(up, Math.ceil(p / o.unit)) : 0;
    const nDn = p < 0 ? Math.min(down, Math.ceil(-p / o.unit)) : 0;
    const cx = qbF(ci * pitch + pitch / 2);
    for (let k = 0; k < up; k++) {
      const on = up - k <= nUp;
      (on ? g : dim).push(`<circle cx="${cx}" cy="${qbF(k * pitch + pitch / 2)}" r="${on ? r : (r * 0.6).toFixed(2)}"/>`);
    }
    base.push(`<circle cx="${cx}" cy="${qbF(up * pitch + pitch / 2)}" r="${(r * 0.45).toFixed(2)}"/>`);
    for (let k = 0; k < down; k++) {
      const on = k + 1 <= nDn;
      (on ? rd : dim).push(`<circle cx="${cx}" cy="${qbF((up + 1 + k) * pitch + pitch / 2)}" r="${on ? r : (r * 0.6).toFixed(2)}"/>`);
    }
  }
  const svg = qbSvg(ci * pitch, (up + down + 1) * pitch,
    `<g fill="${QB_OFF}">${dim.join("")}</g><g fill="rgba(200,210,230,.35)">${base.join("")}</g>`
    + `<g fill="${QB_C.green}" filter="url(#glowG)">${g.join("")}</g>`
    + `<g fill="${QB_C.red}" filter="url(#glowR)">${rd.join("")}</g>`);
  return {svg, first: qbDayKey(d0), last: qbDayKey(d1), days: ci};
}

/* 点阵日历：每周一列（周一到周日），深浅按 |盈亏| / full，有强平的日子加琥珀圈；放不下时只画最近 maxWeeks 周 */
function qbDotCalendar(daily, o) {
  const by = {};
  (daily || []).forEach(x => { by[String(x.date).slice(0, 10)] = x; });
  let d0 = qbDayMs(o.d0);
  const d1 = qbDayMs(o.d1);
  if (isNaN(d0) || isNaN(d1) || d1 < d0 || !(o.full > 0)) return null;
  const monday = t => t - ((new Date(t).getUTCDay() + 6) % 7) * QB_DAY_MS;
  let m0 = monday(d0);
  let weeks = Math.floor((d1 - m0) / QB_DAY_MS / 7) + 1;
  if (o.maxWeeks && weeks > o.maxWeeks) {
    m0 += (weeks - o.maxWeeks) * 7 * QB_DAY_MS;
    d0 = Math.max(d0, m0);
    weeks = o.maxWeeks;
  }
  const pitch = o.pitch, r = o.r, left = 20, top = 18;
  const dots = [], rings = [], months = [];
  let i = 0;
  for (let t = d0; t <= d1; t += QB_DAY_MS, i++) {
    const day = new Date(t);
    const col = Math.floor((t - m0) / QB_DAY_MS / 7), row = (day.getUTCDay() + 6) % 7;
    const cx = qbF(left + col * pitch + pitch / 2), cy = qbF(top + row * pitch + pitch / 2);
    const rec = by[qbDayKey(t)];
    let fill = "rgba(160,174,200,.16)";
    if (rec) {
      const p = Number(rec.pnl_5x_usdt) || 0;
      const a = (0.30 + 0.70 * Math.min(1, Math.abs(p) / o.full)).toFixed(2);
      fill = p > 0 ? `rgba(94,240,143,${a})` : p < 0 ? `rgba(255,122,122,${a})` : "rgba(160,174,200,.30)";
    }
    dots.push(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}"/>`);
    if (rec && rec.liquidations) rings.push(`<circle cx="${cx}" cy="${cy}" r="${r + 2.5}" fill="none" stroke="${QB_C.amber}" stroke-width="1.6"/>`);
    if (day.getUTCDate() === 1 || i === 0) months.push(`<text x="${qbF(left + col * pitch + 2)}" y="11">${day.getUTCMonth() + 1}月</text>`);
  }
  const wd = [[0, "一"], [2, "三"], [4, "五"], [6, "日"]]
    .map(([row, name]) => `<text x="0" y="${qbF(top + row * pitch + pitch / 2 + 4)}">${name}</text>`).join("");
  const svg = qbSvg(left + weeks * pitch, top + 7 * pitch,
    `<g class="qb-axis">${months.join("")}${wd}</g>${dots.join("")}${rings.join("")}`);
  return {svg, first: qbDayKey(d0), last: qbDayKey(d1)};
}

/* ---------- resize 防抖 ---------- */
const QB_RESIZE_FNS = [];
let qbResizeTimer = 0;
function qbOnResize(fn) { QB_RESIZE_FNS.push(fn); }
window.addEventListener("resize", () => {
  clearTimeout(qbResizeTimer);
  qbResizeTimer = setTimeout(() => QB_RESIZE_FNS.forEach(fn => {
    try { fn(); } catch (e) { console.error(e); }
  }), 200);
});

/* ---------- 动效：启动揭幕、卡片模糊渐入、3D 跟手倾斜（样式在 qb.css 末尾） ----------
   启动门：index.html 的 <html> 静态带 qb-boot（页面先整体藏起来）。壁纸有了结果（成功、失败都算）且
   页面数据画完后摘掉它，壁纸和页面同时出现；模拟交易页由 paper.js 调 qbPageReady()，其它页不等数据。
   最晚在导航开始后 2.5s 揭幕，之后才到的壁纸淡入替换。
   入场：.page 里最外层的 .card/.panel（和模拟交易页两行说明文字）先挂 qb-fog（透明），进入视口时换成 qb-in
   播一次 qbBlurIn，同一批按位置从上到下、从左到右错峰。揭幕或切页后 2.5s 内新画出来的卡片照样入场；
   再往后（定时刷新、手动刷新）已在视口里的新卡片直接显示，不再闪一遍。切页时 CSS 动画会自然重播。
   脚本执行时已过 3.8s（CSS 的 4s 兜底已经或马上把页面显示出来）或系统要求减少动态效果：不做入场。 */
const QB_RM = window.matchMedia("(prefers-reduced-motion: reduce)");
const QB_FOG_SEL = ".card, .panel, .pp-sec, .pp-foot";
const QB_LATE_MS = 3800, QB_WAIT_MS = 2500;
const QB_BOOT = {wp: false, page: false, done: false, until: 0, seen: new Set()};  // seen：揭幕前已进入视口的卡片
const QB_FX = {on: "IntersectionObserver" in window && !QB_RM.matches && performance.now() < QB_LATE_MS};

function qbFogTarget(el) {
  if (!el.isConnected || !el.matches(QB_FOG_SEL) || !el.closest(".page")) return false;
  return !el.parentElement.closest(".card, .panel");  // 嵌在面板里的小卡跟着面板一起出现
}
function qbInView(el) {
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.bottom > 0 && r.top < window.innerHeight;
}
const QB_IO = QB_FX.on ? new IntersectionObserver(entries => {
  const play = [];
  entries.forEach(en => {
    const el = en.target;
    if (!el.isConnected || !el.classList.contains("qb-fog")) { QB_IO.unobserve(el); QB_BOOT.seen.delete(el); return; }
    if (!QB_BOOT.done) { if (en.isIntersecting) QB_BOOT.seen.add(el); else QB_BOOT.seen.delete(el); }
    else if (en.isIntersecting) play.push(el);
  });
  qbPlay(play, 0);
}) : null;
function qbFog(el) {
  if (el.classList.contains("qb-in")) return;
  el.classList.add("qb-fog");
  QB_IO.observe(el);  // 重复 observe 同一个元素不会重复登记
}
/* 一批卡片按位置排序后错峰入场（每张晚 0.06s，最多错开 8 张） */
function qbPlay(els, base) {
  if (!els.length) return;
  const at = new Map(els.map(el => [el, el.getBoundingClientRect()]));
  els.sort((a, b) => (at.get(a).top - at.get(b).top) || (at.get(a).left - at.get(b).left));
  els.forEach((el, i) => {
    QB_IO.unobserve(el);
    QB_BOOT.seen.delete(el);
    el.style.setProperty("--qb-in-delay", `${(base + Math.min(i, 8) * 0.06).toFixed(2)}s`);
    el.classList.remove("qb-fog");
    el.classList.add("qb-in");
  });
}
function qbFxOff() {
  QB_FX.on = false;
  if (QB_IO) QB_IO.disconnect();
  QB_BOOT.seen.clear();
  document.querySelectorAll(".qb-fog").forEach(el => el.classList.remove("qb-fog"));
}
/* 新画出来的卡片：启动中、入场窗口内、或不在视口里 -> 等进入视口再入场；否则直接显示 */
function qbOnNew(el) {
  if (el.classList.contains("qb-in")) return;
  if (el.classList.contains("qb-fog") || !QB_BOOT.done || performance.now() < QB_BOOT.until || !qbInView(el)) qbFog(el);
}
function qbForget(node) {
  [node, ...node.querySelectorAll(".qb-fog")].forEach(el => {
    if (el.classList.contains("qb-fog")) { QB_IO.unobserve(el); QB_BOOT.seen.delete(el); }
  });
}
if (QB_FX.on) {
  document.querySelectorAll(".page").forEach(p => p.querySelectorAll(QB_FOG_SEL).forEach(el => {
    if (qbFogTarget(el)) qbFog(el);
  }));
  // 切到另一页：延长入场窗口；挂了 qb-in 的卡片由 CSS 重播，其余的重新等进入视口
  const pageMo = new MutationObserver(recs => {
    if (!QB_FX.on) return;
    const was = new Map();
    recs.forEach(r => { if (!was.has(r.target)) was.set(r.target, /(^|\s)active(\s|$)/.test(r.oldValue || "")); });
    was.forEach((active, page) => {
      if (active || !page.classList.contains("active")) return;
      QB_BOOT.until = Math.max(QB_BOOT.until, performance.now() + QB_WAIT_MS);
      page.querySelectorAll(QB_FOG_SEL).forEach(el => { if (qbFogTarget(el)) qbFog(el); });
    });
  });
  document.querySelectorAll(".page").forEach(p => pageMo.observe(p, {attributes: true, attributeFilter: ["class"], attributeOldValue: true}));
  const main = document.querySelector("main");
  if (main) new MutationObserver(recs => {
    if (!QB_FX.on) return;
    recs.forEach(r => {
      r.removedNodes.forEach(n => { if (n.nodeType === 1) qbForget(n); });
      r.addedNodes.forEach(n => {
        if (n.nodeType !== 1 || !n.isConnected) return;
        if (qbFogTarget(n)) { qbOnNew(n); return; }
        n.querySelectorAll(QB_FOG_SEL).forEach(el => { if (qbFogTarget(el)) qbOnNew(el); });
      });
    });
  }).observe(main, {childList: true, subtree: true});
}

function qbReveal() {
  if (QB_BOOT.done) return;
  QB_BOOT.done = true;
  const root = document.documentElement;
  if (QB_FX.on && performance.now() >= QB_LATE_MS) qbFxOff();
  if (QB_FX.on) {
    root.classList.add("qb-enter");
    setTimeout(() => root.classList.remove("qb-enter"), 1700);
    QB_BOOT.until = Math.max(QB_BOOT.until, performance.now() + QB_WAIT_MS);
  }
  root.classList.remove("qb-boot");
  if (!QB_FX.on) return;
  try {
    // IntersectionObserver 的回报是异步的：刚挂上 qb-fog 的卡片还没回报，按当前位置补算一遍
    qbPlay([...document.querySelectorAll(".qb-fog")].filter(el => QB_BOOT.seen.has(el) || qbInView(el)), 0.12);
  } catch (e) {
    console.error(e);
    qbFxOff();
  }
  QB_BOOT.seen.clear();
}
function qbBootCheck() { if (QB_BOOT.wp && QB_BOOT.page) qbReveal(); }
/* 页面首屏画完（paper.js 每次读取后都调；只有第一次有用） */
function qbPageReady() {
  if (QB_BOOT.page) return;
  QB_BOOT.page = true;
  setTimeout(qbBootCheck, 0);  // 下一个任务再揭幕：刚画出来的卡片先由 MutationObserver 挂上 qb-fog
}
/* 壁纸请求结束（changed = 背景确实变了）：启动阶段记一笔；揭幕之后（晚到、换一张、跨过 760px）淡入 */
function qbBootWp(changed) {
  try {
    if (!QB_BOOT.done) { QB_BOOT.wp = true; qbBootCheck(); }
    else if (changed) qbWpFade();
  } catch (e) {
    console.error(e);
  }
}
function qbWpFade() {
  if (QB_RM.matches) return;
  const bg = document.getElementById("qb-bg");
  if (bg && bg.animate) bg.animate([{opacity: 0}, {opacity: 1}], {duration: 900, easing: "ease-out"});
  // 电脑横幅是整块壁纸，跟着上浮淡入；手机横幅是透明 peek 区，不动（里面是毛玻璃按钮）
  const banner = document.getElementById("pp-banner");
  if (banner && banner.animate && !QB_MQ.matches && banner.offsetParent) {
    banner.animate([{opacity: 0, transform: "translateY(14px)"}, {opacity: 1, transform: "none"}],
      {duration: 900, easing: "cubic-bezier(.23, 1, .32, 1)"});
  }
}
// api.js 的 DOMContentLoaded 先跑（它切到要打开的页）；不是模拟交易页就不等数据
document.addEventListener("DOMContentLoaded", () => {
  if (!document.querySelector("#page-paper.active")) qbPageReady();
});
setTimeout(qbReveal, Math.max(0, QB_WAIT_MS - performance.now()));

/* 3D 跟手倾斜：卡片绕 X/Y 轴跟着鼠标倾斜（鼠标所在的一侧压下去），投影反向偏移。
   只认鼠标，只在可悬停的精确指针上；含 canvas 的卡片不倾斜（ECharts 提示框按未变换的坐标定位）。
   进入卡片时缓存中心和尺寸（倾斜中 getBoundingClientRect 会把自身的旋转算进去），rAF 节流，每帧最多写一次。
   大卡片角度按尺寸缩小，避免夸张变形。 */
(function qbTilt() {
  const fine = window.matchMedia("(hover: hover) and (pointer: fine)");
  const vars = ["--qb-tx", "--qb-ty", "--qb-sx", "--qb-sy"];
  let over = null, card = null, box = null, raf = 0, x = 0, y = 0;
  function off() {
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    over = null;
    if (!card) return;
    vars.forEach(v => card.style.removeProperty(v));
    card.classList.remove("qb-tilt");
    card = null;
    box = null;
  }
  function frame() {
    raf = 0;
    if (!card) return;
    const px = Math.max(-0.5, Math.min(0.5, (x - box.cx) / box.w));
    const py = Math.max(-0.5, Math.min(0.5, (y - box.cy) / box.h));
    const mx = 6 * Math.min(1, 220 / box.h), my = 8 * Math.min(1, 300 / box.w);
    card.style.setProperty("--qb-tx", `${(-py * 2 * mx).toFixed(2)}deg`);
    card.style.setProperty("--qb-ty", `${(px * 2 * my).toFixed(2)}deg`);
    card.style.setProperty("--qb-sx", `${(-px * 24).toFixed(1)}px`);
    card.style.setProperty("--qb-sy", `${(-py * 24).toFixed(1)}px`);
  }
  document.addEventListener("pointermove", e => {
    if (e.pointerType !== "mouse" || !fine.matches || QB_RM.matches) { off(); return; }
    const hit = e.target instanceof Element ? e.target.closest(".page .card") : null;
    if (hit !== over) {
      off();
      over = hit;
      if (hit && !hit.classList.contains("qb-fog") && !hit.querySelector("canvas")) {
        const r = hit.getBoundingClientRect();
        card = hit;
        box = {cx: r.left + r.width / 2, cy: r.top + r.height / 2,
               w: Math.max(1, hit.offsetWidth || r.width), h: Math.max(1, hit.offsetHeight || r.height)};
        card.classList.add("qb-tilt");
      }
    }
    if (!card) return;
    x = e.clientX;
    y = e.clientY;
    if (!raf) raf = requestAnimationFrame(frame);
  }, {passive: true});
  document.addEventListener("mouseout", e => { if (!e.relatedTarget) off(); });  // 鼠标移出窗口
  window.addEventListener("blur", off);
  window.addEventListener("scroll", off, {passive: true});
})();

/* ---------- 分段滑块（.seg.qb-slide）：选中的青色胶囊跟着点击滑过去，鼠标下有一块凹陷跟着移（样式在 qb.css） ----------
   参考 site-visual-system 第 10 节「滑动高亮」（JellyNav）：两块滑动块各管各的。thumb 跟着带 .on 的按钮
   （选中是状态，触屏也跟）；hover 跟着鼠标和键盘焦点（指针反馈，只在可悬停的精确指针上），移出轨道只淡出、
   不归零，下次从上次停留的地方滑过去。量的是按钮相对轨道的偏移，页面滚动不用重算。
   谁改了 .on 都行（paper.js 的 ppSetPressed）：MutationObserver 看到就滑过去。首次定位、所在的页从隐藏变可见、
   尺寸变化后都瞬移归位（ResizeObserver），不能带着弹性从一个错的位置滑过来。 */
function qbFocusVisible(el) {
  try { return el.matches(":focus-visible"); } catch (e) { return false; }
}
function qbSegSlide(track) {
  if (track.dataset.qbSlide) return;
  track.dataset.qbSlide = "1";
  const mk = cls => {
    const s = document.createElement("span");
    s.className = cls;
    s.setAttribute("aria-hidden", "true");
    return s;
  };
  const hover = mk("qb-seg-hover"), thumb = mk("qb-seg-thumb");
  track.prepend(hover, thumb);  // 同层叠里 thumb 在 hover 上面，按钮（z-index 1）在两者上面
  const fine = window.matchMedia("(hover: hover) and (pointer: fine)");
  function place(el, btn, animate) {
    const w = btn ? btn.getBoundingClientRect().width : 0;
    if (!w) { el.classList.remove("is-on"); return false; }  // 所在的页隐藏着，量不到；变可见时 ResizeObserver 再来
    const x = btn.getBoundingClientRect().left - track.getBoundingClientRect().left - track.clientLeft;
    if (!animate) el.classList.add("qb-seg-still");
    el.style.setProperty("--qb-seg-x", `${x.toFixed(2)}px`);
    el.style.width = `${w.toFixed(2)}px`;
    if (!animate) {
      void el.offsetWidth;  // 先让无过渡的归位生效，再把过渡还回去
      el.classList.remove("qb-seg-still");
    }
    el.classList.add("is-on");  // 原来没显示的话照常淡入（透明度的过渡在归位之后才还回来）
    return true;
  }
  function sync(animate) {
    const ok = place(thumb, track.querySelector(":scope > button.on"), animate);
    track.classList.toggle("qb-slid", ok);  // 放上去之前，选中的按钮自己带青底（qb.css）
  }
  sync(false);
  new MutationObserver(recs => {
    if (thumb.parentNode !== track) { track.prepend(hover, thumb); sync(false); return; }  // 按钮被整体重画过
    // 只看按钮的 class：两块滑动块自己的 class 变化（is-on、qb-seg-still）不能再触发，否则会死循环
    if (recs.some(r => r.type === "attributes" && r.target.parentNode === track && r.target.tagName === "BUTTON")) sync(true);
    else if (recs.some(r => r.type === "childList")) sync(false);
  }).observe(track, {childList: true, subtree: true, attributes: true, attributeFilter: ["class"]});
  if (window.ResizeObserver) {
    const ro = new ResizeObserver(() => sync(false));
    ro.observe(track);
    track.querySelectorAll(":scope > button").forEach(b => ro.observe(b));
  }
  let hoverAt = null;
  const hoverTo = btn => { place(hover, btn, hoverAt !== null); hoverAt = btn; };
  track.addEventListener("pointerover", e => {
    if (e.pointerType !== "mouse" || !fine.matches) return;
    const b = e.target instanceof Element ? e.target.closest("button") : null;
    if (b && b.parentNode === track) hoverTo(b);
  });
  track.addEventListener("pointerleave", () => hover.classList.remove("is-on"));
  track.addEventListener("focusin", e => {
    if (fine.matches && e.target.parentNode === track && qbFocusVisible(e.target)) hoverTo(e.target);
  });
  track.addEventListener("focusout", () => { if (!track.matches(":hover")) hover.classList.remove("is-on"); });
}
document.querySelectorAll(".seg.qb-slide").forEach(qbSegSlide);

/* ---------- 弹出窗口：遮罩变暗变模糊，窗口高斯模糊渐入（雾中浮现），退场反向快收（样式在 qb.css） ----------
   结构：<div class="qb-pop" hidden><div class="qb-pop-scrim" data-qb-pop-close></div><div class="qb-pop-win" role="dialog">…
   挂在 <body> 下。打开时锁住页面滚动（有滚动条时保留槽位，页面不左右跳）；Esc、点遮罩、带 data-qb-pop-close 的按钮
   都能关（搜索框里有字时 Esc 先清空）；Tab 只在窗口里循环；关掉后焦点回到打开它的按钮。
   系统要求减少动态效果时只淡入，关闭不等动画。同一时间只开一个。 */
const QB_POP = {el: null, opener: null, timer: 0};
function qbPopOpen(pop, opener, focusEl) {
  if (QB_POP.el && QB_POP.el !== pop) qbPopClose(QB_POP.el, true);
  if (!pop.dataset.qbPop) {
    pop.dataset.qbPop = "1";
    pop.addEventListener("click", e => {
      if (e.target instanceof Element && e.target.closest("[data-qb-pop-close]")) qbPopClose(pop);
    });
  }
  clearTimeout(QB_POP.timer);
  QB_POP.el = pop;
  QB_POP.opener = opener || null;
  const root = document.documentElement;
  if (window.innerWidth > root.clientWidth) root.classList.add("qb-lock-gutter");
  root.classList.add("qb-lock");
  pop.classList.remove("is-out");
  pop.hidden = false;
  pop.classList.add("is-in");
  if (opener) opener.setAttribute("aria-expanded", "true");
  const target = focusEl || pop.querySelector(".qb-pop-win");
  if (target) target.focus({preventScroll: true});
}
function qbPopClose(pop, now = false) {
  if (!pop || QB_POP.el !== pop) return;
  const opener = QB_POP.opener;
  QB_POP.el = null;
  QB_POP.opener = null;
  document.documentElement.classList.remove("qb-lock", "qb-lock-gutter");
  pop.classList.remove("is-in");
  const done = () => { pop.hidden = true; pop.classList.remove("is-out"); };
  if (now || QB_RM.matches) {
    done();
  } else {
    pop.classList.add("is-out");
    QB_POP.timer = setTimeout(done, 220);  // 退场动画 0.2s（qb.css）
  }
  if (opener) {
    opener.setAttribute("aria-expanded", "false");
    if (opener.isConnected) opener.focus({preventScroll: true});
  }
}
document.addEventListener("keydown", e => {
  const pop = QB_POP.el;
  if (!pop) return;
  if (e.key === "Escape") {
    e.preventDefault();
    const t = e.target;
    if (t instanceof HTMLInputElement && t.type === "search" && t.value) {
      t.value = "";
      t.dispatchEvent(new Event("input", {bubbles: true}));
      return;
    }
    qbPopClose(pop);
    return;
  }
  if (e.key !== "Tab") return;
  const items = [...pop.querySelectorAll("button, input, [tabindex]:not([tabindex='-1'])")]
    .filter(x => !x.disabled && x.getClientRects().length);
  if (!items.length) return;
  const first = items[0], last = items[items.length - 1], at = document.activeElement;
  const out = !pop.contains(at) || at === pop.querySelector(".qb-pop-win");
  if (e.shiftKey ? (at === first || out) : (at === last || !pop.contains(at))) {
    e.preventDefault();
    (e.shiftKey ? last : first).focus();
  }
});

/* ---------- 壁纸：浏览器直接取 t.alcy.cc 的随机图，同时备着服务器 /api/wallpaper；≤760px 用手机竖图 ----------
   t.alcy.cc（腾讯 EdgeOne CDN）的 /pc?json、/mp?json 返回一张随机图的固定地址，带跨域头；图片地址本身
   只有带查询串时才回跨域头（实测），所以取图时加 ?qb=1。整张图 fetch 成 blob，用同源的 blob: 地址：
   亮度能算、背景和电脑横幅共用这一张、不重复下载。图片 Cache-Control 30 天，再打开走浏览器缓存。
   t.alcy.cc 的图经常没有 CDN 缓存（EO-Cache-Status: MISS），国内实测单张只有 10–30 KB/s，几百 KB 的图要十几秒以上；
   服务器那条（当天缓存的 4 张，按 slot 轮换）1–4 s。所以两条赛跑：直连先跑 0.8 s，到点还没拿到图就同时请求
   服务器那条，谁先拿到图用谁，另一条中止（以前是直连等满 15 s 才换服务器，手机上要 15–20 s 才出壁纸）。
   本机按 pc/mp 记住当前这张（直连的图片地址，或服务器的 srv:slot）：同一天再打开还是它，第二天换新的，
   「换一张」随时换一张新的。两条都取不到时用回退背景，不提示。
   不发 Referer、不带 Cookie；t.alcy.cc 能看到访客的 IP。 */
const QB_WP = {url: null, req: 0, ctl: null};
const QB_WP_SRC = "https://t.alcy.cc";
const QB_WP_PIC_RE = /^https:\/\/t\.alcy\.cc\/pic\/(?:pc|mp)\/[\w.-]+\.(?:webp|jpe?g|png)$/;
const QB_WP_SRV_RE = /^srv:([0-3])$/;  // 记住的是服务器那条的第几张
const QB_WP_TYPES = ["image/webp", "image/jpeg", "image/png"];
const QB_WP_MIN_BYTES = 10 * 1024, QB_WP_MAX_BYTES = 8 * 1024 * 1024;
const QB_WP_HEAD_MS = 800;  // 赛跑时先跑的那条领先多久
try { localStorage.removeItem("qb_wp_off"); } catch (e) { /* 存储被禁用 */ }  // 「关闭壁纸」已去掉：以前关过的设备恢复显示
function qbToday() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}
/* 服务器那条备用来源的 slot（0–3，当天有效）；「换一张」时加 1 */
function qbWpSlot() {
  try {
    const s = JSON.parse(localStorage.getItem("qb_wp_slot") || "null");
    if (s && s.day === qbToday() && Number.isInteger(s.slot) && s.slot >= 0 && s.slot < 4) return s.slot;
  } catch (e) { /* 坏值按 0 处理 */ }
  return 0;
}
/* 回退到无壁纸背景；返回之前是否有壁纸（背景是否真的变了） */
function qbWpClear() {
  const root = document.documentElement;
  const had = root.classList.contains("has-wp");
  root.classList.remove("has-wp");
  root.style.removeProperty("--qb-wp");
  root.style.removeProperty("--qb-k");
  if (QB_WP.url) { URL.revokeObjectURL(QB_WP.url); QB_WP.url = null; }
  return had;
}

/* 壁纸亮度 -> --qb-k（0~1）：按背景层同样的裁切（cover，水平居中、垂直 30%）缩成小图，
   算感知亮度的均值。中等亮度及更暗的图 k=0，保持 v3 原样；越亮 k 越大，qb.css 把暗层和玻璃底一起加深。
   blob: 地址与页面同源，画布不会被污染；算亮度失败按 0 处理（即 v3 原值）；图片解不开返回 null（换下一个来源）。 */
// 标定（alcy 样图，按页面同样裁切）：效果图用的那张 0.76 → k≈0.2，接近 v3 原样；粉色浅图 0.79 → 0.5；白底浅图 0.84 → 1
const QB_WP_LUMA_LO = 0.74, QB_WP_LUMA_HI = 0.84;
async function qbWpTone(url) {
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
  } catch (e) {
    return null;
  }
  try {
    const vw = Math.max(1, window.innerWidth), vh = Math.max(1, window.innerHeight);
    const cw = 48, ch = Math.max(8, Math.min(96, Math.round(cw * vh / vw)));
    const c = document.createElement("canvas");
    c.width = cw; c.height = ch;
    const g = c.getContext("2d", {willReadFrequently: true});
    const s = Math.max(cw / img.naturalWidth, ch / img.naturalHeight);
    const dw = img.naturalWidth * s, dh = img.naturalHeight * s;
    g.drawImage(img, (cw - dw) / 2, (ch - dh) * 0.3, dw, dh);
    const px = g.getImageData(0, 0, cw, ch).data;
    let sum = 0;
    for (let i = 0; i < px.length; i += 4) sum += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
    const luma = sum / (px.length / 4) / 255;
    const k = Math.max(0, Math.min(1, (luma - QB_WP_LUMA_LO) / (QB_WP_LUMA_HI - QB_WP_LUMA_LO)));
    console.info(`[qb] wallpaper luma=${luma.toFixed(3)} k=${k.toFixed(2)}`);
    return k;
  } catch (e) {
    return 0;
  }
}
/* 本机记住的当前这张（当天有效，pc/mp 分开记）：直连的图片地址，或者 srv:slot */
function qbWpPick(kind) {
  try {
    const p = JSON.parse(localStorage.getItem("qb_wp_pick") || "null");
    const v = p && p.day === qbToday() ? String(p[kind] || "") : "";
    if (QB_WP_PIC_RE.test(v) || QB_WP_SRV_RE.test(v)) return v;
  } catch (e) { /* 坏值当没有 */ }
  return null;
}
function qbWpRemember(kind, pick) {
  try {
    let p = JSON.parse(localStorage.getItem("qb_wp_pick") || "null");
    if (!p || typeof p !== "object" || p.day !== qbToday()) p = {day: qbToday()};
    p[kind] = pick;
    localStorage.setItem("qb_wp_pick", JSON.stringify(p));
  } catch (e) { /* 存不下就不记，下次打开换一张 */ }
}
/* 一次有界的 GET：ms 毫秒内连正文一起读完，否则中止；声明的长度超过 maxBytes 时不读正文 */
async function qbWpGet(url, signal, {as, ms, maxBytes = 0, init = {}}) {
  const ctl = new AbortController();
  const stop = () => ctl.abort();
  const timer = setTimeout(stop, ms);
  signal.addEventListener("abort", stop, {once: true});
  try {
    const r = await fetch(url, {...init, signal: ctl.signal});
    const type = (r.headers.get("Content-Type") || "").split(";")[0].trim().toLowerCase();
    if (r.status !== 200) { stop(); return {status: r.status, type, body: null}; }
    if (maxBytes && Number(r.headers.get("Content-Length")) > maxBytes) { stop(); throw new Error("too large"); }
    return {status: r.status, type, body: as === "text" ? await r.text() : await r.blob()};
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
  }
}
const QB_WP_DIRECT = {referrerPolicy: "no-referrer", credentials: "omit"};
/* 直连 t.alcy.cc 取一次：pick 为空时先用 ?json 抽一张随机图的地址 */
async function qbWpDirectOnce(kind, pick, signal) {
  try {
    if (!pick) {
      const j = await qbWpGet(`${QB_WP_SRC}/${kind}?json`, signal, {as: "text", ms: 6000, init: QB_WP_DIRECT});
      pick = String(j.body || "").trim();
      if (!QB_WP_PIC_RE.test(pick)) throw new Error(`json ${j.status} ${pick.slice(0, 80)}`);
    }
    // 赛跑里服务器那条更快时这条会被中止；服务器那条失败时它可以一直跑到 30 s
    const r = await qbWpGet(`${pick}?qb=1`, signal, {as: "blob", ms: 30000, maxBytes: QB_WP_MAX_BYTES, init: QB_WP_DIRECT});
    if (r.status !== 200 || !QB_WP_TYPES.includes(r.type)) throw new Error(`image ${r.status} ${r.type}`);
    if (r.body.size < QB_WP_MIN_BYTES || r.body.size > QB_WP_MAX_BYTES) throw new Error(`size ${r.body.size}`);
    return {blob: r.body, pick};
  } catch (e) {
    if (!signal.aborted) console.info(`[qb] wallpaper direct failed: ${e.message || e}`);
    return null;
  }
}
/* 直连：先试 pick（本机记住的那张），没有或取不到再抽一张新的 */
async function qbWpDirect(kind, pick, signal) {
  const got = pick ? await qbWpDirectOnce(kind, pick, signal) : null;
  return got || signal.aborted ? got : qbWpDirectOnce(kind, null, signal);
}
/* 备用：服务器当天缓存的 4 张（同源；服务器那边还会试 t.mwm.moe）。slot 默认是背景当前那张；
   paper.js 的交易周报卡片传别的 slot，免得卡片和背景是同一张图 */
async function qbWpServer(kind, signal, slot = qbWpSlot()) {
  try {
    const r = await qbWpGet(`/api/wallpaper?kind=${kind}&slot=${slot}`, signal, {as: "blob", ms: 40000});
    return r.status === 200 && r.body.size ? {blob: r.body, pick: null, slot} : null;
  } catch (e) {
    return null;
  }
}
/* 两条来源赛跑：first 先跑 headMs 毫秒，到点还没拿到图（或者已经失败）就同时跑 second，
   先拿到图的那条胜出，另一条中止。来源是 signal => Promise<结果 | null>，不抛异常。两条都失败返回 null */
async function qbWpRace(first, second, signal, headMs = QB_WP_HEAD_MS) {
  if (signal.aborted) return null;
  const c1 = new AbortController(), c2 = new AbortController();
  const stop = () => { c1.abort(); c2.abort(); };
  signal.addEventListener("abort", stop, {once: true});
  const run = (src, s) => Promise.resolve().then(() => src(s)).catch(() => null);
  try {
    const p1 = run(first, c1.signal);
    let timer = 0;
    const early = await Promise.race([p1, new Promise(r => { timer = setTimeout(r, headMs, null); })]);
    clearTimeout(timer);
    if (early || signal.aborted) return early || null;
    const p2 = run(second, c2.signal);
    return await new Promise(res => {
      let left = 2;
      const end = (v, loser) => {
        if (v) { loser.abort(); res(v); } else if (--left === 0) res(null);
      };
      p1.then(v => end(v, c2));
      p2.then(v => end(v, c1));
    });
  } finally {
    signal.removeEventListener("abort", stop);
  }
}
/* 取一张图：直连（先试 pick）和服务器那条（slot）赛跑，默认直连先跑；srvFirst 时服务器先跑。
   返回 {blob, pick, slot}（pick 为 null 表示是服务器的图）或 null。paper.js 的交易周报卡片也用它 */
function qbWpFetch(kind, signal, {pick = null, slot = qbWpSlot(), srvFirst = false} = {}) {
  const direct = s => qbWpDirect(kind, pick, s);
  const server = s => qbWpServer(kind, s, slot);
  return srvFirst ? qbWpRace(server, direct, signal) : qbWpRace(direct, server, signal);
}
function qbWpApply(url, k) {
  const old = QB_WP.url;
  QB_WP.url = url;
  const root = document.documentElement;
  root.style.setProperty("--qb-k", k.toFixed(3));
  root.style.setProperty("--qb-wp", `url("${url}")`);
  root.classList.add("has-wp");
  if (old) URL.revokeObjectURL(old);
}
/* 取壁纸并换上。fresh=true（「换一张」）时直连抽一张新的、服务器那条用下一个 slot；
   今天记住的是服务器那张时让服务器先跑（浏览器缓存到北京时间次日 0 点，几乎立刻就有）。
   新请求会中止还没完成的旧请求 */
async function qbWallpaper(fresh = false) {
  const req = ++QB_WP.req;
  if (QB_WP.ctl) QB_WP.ctl.abort();
  const ctl = QB_WP.ctl = new AbortController();
  const kind = QB_MQ.matches ? "mp" : "pc";
  const saved = fresh ? null : qbWpPick(kind);
  const srv = QB_WP_SRV_RE.exec(saved || "");
  const slot = srv ? Number(srv[1]) : qbWpSlot();
  let got = await qbWpFetch(kind, ctl.signal, {pick: srv ? null : saved, slot, srvFirst: !!srv});
  for (let retry = 0; got; retry++) {
    if (req !== QB_WP.req) return;
    const url = URL.createObjectURL(got.blob);
    const k = await qbWpTone(url);
    if (req !== QB_WP.req) { URL.revokeObjectURL(url); return; }  // 过期的请求
    if (k !== null) {
      qbWpRemember(kind, got.pick || `srv:${got.slot}`);
      qbWpApply(url, k);
      qbBootWp(true);  // 启动揭幕要等壁纸有了结果（成功或失败都算）
      return;
    }
    URL.revokeObjectURL(url);
    if (retry) break;
    // 图片解不开：直连的那张换服务器那条再试一次，服务器的那张换直连
    got = got.pick ? await qbWpServer(kind, ctl.signal, slot) : await qbWpDirect(kind, null, ctl.signal);
  }
  if (req === QB_WP.req) qbBootWp(qbWpClear());  // 都取不到：回退背景，不提示
}
document.addEventListener("click", e => {
  if (!e.target.closest('[data-qb-wp="next"]')) return;
  try {
    localStorage.setItem("qb_wp_slot", JSON.stringify({day: qbToday(), slot: (qbWpSlot() + 1) % 4}));
  } catch (e2) { /* 存储被禁用：备用来源停在 slot 0 */ }
  qbWallpaper(true);
});
QB_MQ.addEventListener("change", () => { qbWallpaper(); qbRedotAll(); });
qbWallpaper();
