/* ---------- Crypto 公开执行数据成熟度（只读、无账户/交易入口） ---------- */
const CRYPTO_TRACK_LABELS = {
  trade_ohlcv: "成交K线", mark: "标记价格", index: "指数价格",
  bid_ask_spread: "买卖价差", bbo: "最优买卖", depth_snapshot: "Top5深度",
  capture_latency: "采集延迟", open_interest: "持仓量", funding: "资金费率",
  aggressor_volume: "主动成交量",
};
const CRYPTO_STATUS = {
  ONLINE: ["在线", "#3fb950"], COLLECTING: ["采集中", "#58a6ff"],
  MANIFEST_READY_PENDING_DEEP_AUDIT: ["manifest就绪(待深审)", "#d29922"],
  STALE: ["心跳陈旧", "#d29922"], CLOCK_SKEW: ["时钟异常", "#f85149"],
  BUDGET_EXHAUSTED: ["请求预算耗尽", "#f85149"],
  ERROR: ["数据损坏/错误", "#f85149"], DEGRADED: ["部分在线", "#d29922"],
  NOT_STARTED: ["尚未开始", "#8b949e"],
};

function cryptoStatusBadge(status) {
  const item = CRYPTO_STATUS[status] || [status || "未知", "#8b949e"];
  return `<span class="badge" style="color:${item[1]};border:1px solid ${item[1]};background:transparent">${esc(item[0])}</span>`;
}

function cryptoTrackTable(rows, required) {
  if (!rows || !rows.length) return `<div class="empty">无轨道信息</div>`;
  return `<table style="font-size:12px"><tr>
    <th class="left">数据轨</th>${required ? "<th>周期</th>" : ""}<th>状态</th><th>行数</th><th>完整日</th><th>审计</th><th class="left">最近数据</th>
  </tr>${rows.map(r => {
    const ok = r.status === "OK" && r.audit_passed;
    const statusColor = ok ? "var(--green)" : r.status === "MISSING" ? "var(--muted)" : "var(--amber)";
    return `<tr>
      <td class="left">${esc(CRYPTO_TRACK_LABELS[r.track] || r.track)}</td>
      ${required ? `<td>${esc(r.timeframe || "-")}</td>` : ""}
      <td style="color:${statusColor}">${esc(r.status || "MISSING")}</td>
      <td>${Number(r.rows || 0).toLocaleString()}</td><td>${Number(r.complete_days || 0)}</td>
      <td class="${r.audit_passed ? "pos" : "neg"}">${r.audit_passed ? "通过" : "未通过"}</td>
      <td class="left" style="color:var(--muted)">${esc(r.last_update || "-")}</td>
    </tr>`;
  }).join("")}</table>`;
}

function cryptoSymbolPanel(row) {
  const c = row.collector || {};
  const hash = row.execution_data_hash ? String(row.execution_data_hash).slice(0, 16) : "-";
  const calls = `${Number(c.public_calls_today || 0).toLocaleString()} / ${Number(c.public_call_limit || 0).toLocaleString()}`;
  const reasons = (row.reasons || []).slice(0, 8);
  const warnings = reasons.length
    ? `<div style="margin-top:10px;color:var(--amber);font-size:12px">${reasons.map(x => `• ${esc(x)}`).join("<br>")}</div>`
    : `<div style="margin-top:10px;color:var(--green);font-size:12px">manifest 轻量检查未发现异常</div>`;
  return `<div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px">
      <h3 style="margin:0;color:var(--text)">${esc(row.symbol)}</h3>${cryptoStatusBadge(row.status)}
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px;font-size:12px;color:var(--muted);margin-bottom:12px">
      <div>采集器：${cryptoStatusBadge(c.status)}</div>
      <div>最近快照：${esc(c.last_snapshot_ts || "-")}</div>
      <div>快照年龄：${c.snapshot_age_seconds == null ? "-" : fmt(c.snapshot_age_seconds, 0) + " 秒"}</div>
      <div>今日公开调用：${esc(calls)}</div>
      <div>今日剩余预算：${Number(c.public_calls_remaining || 0).toLocaleString()}</div>
      <div>连续端点失败：${c.consecutive_endpoint_failures == null ? "-" : Number(c.consecutive_endpoint_failures)}</div>
      <div>execution hash：<code>${esc(hash)}</code></div>
      <div>required完整日：${Number(row.required_complete_days || 0)}</div>
      <div>spread完整日：${Number(row.spread_complete_days || 0)}</div>
      <div>有效进度：${Number(row.effective_complete_days || 0)} / ${Number(row.days_required || 90)}</div>
    </div>
    ${warnings}
    <h3 style="margin-top:16px">历史可回填 required 轨</h3>
    <div style="overflow-x:auto">${cryptoTrackTable(row.required_tracks, true)}</div>
    <h3 style="margin-top:16px">只能前向积累的执行轨</h3>
    <div style="overflow-x:auto">${cryptoTrackTable(row.forward_tracks, false)}</div>
    <div style="margin-top:10px;color:var(--muted);font-size:11px">
      页面仅做 manifest/心跳轻量检查；完整 Parquet/WAL 内容重算由每日 exec-audit 完成。主动成交量在无去重游标采集器前保持 MISSING，不用 ticker 成交量伪造。
    </div>
  </div>`;
}

/* ---------- 公开数据闭合 / 本机同步状态（S1，只读、失败关闭） ---------- */
const PUBLIC_DATA_STATUS = {
  ok: ["已闭合可同步", "#3fb950"], active: ["本机已导入", "#3fb950"],
  empty: ["暂无已闭合文件", "#d29922"], stale: ["状态已陈旧", "#d29922"],
  absent: ["未报告 / 未导入", "#8b949e"], not_applicable: ["不适用", "#8b949e"],
  invalid: ["无效 / 已损坏", "#f85149"], error: ["读取错误", "#f85149"],
};

function publicDataBadge(status) {
  const item = PUBLIC_DATA_STATUS[status] || [status || "未知", "#8b949e"];
  return `<span class="badge" style="color:${item[1]};border:1px solid ${item[1]};background:transparent">${esc(item[0])}</span>`;
}

function shortHash(h) {
  return h ? String(h).slice(0, 12) : "-";
}

function fmtBytes(n) {
  const v = Number(n || 0);
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${(v / 1024 / 1024).toFixed(2)} MB`;
}

function serverCanonicalPanel(s) {
  const rows = [
    ["最近闭合(自然日)", esc(s.latest_closed_date || "-")],
    ["最近Crypto UTC日", esc(s.latest_crypto_utc_day || "-")],
    ["文件数", s.n_files == null ? "-" : Number(s.n_files).toLocaleString()],
    ["总字节", s.total_bytes == null ? "-" : esc(fmtBytes(s.total_bytes))],
    ["snapshot hash", `<code>${esc(shortHash(s.snapshot_sha256))}</code>`],
    ["生成时间", esc(s.generated_at || "-")],
  ];
  const cov = (s.coverage && s.coverage.crypto) || {};
  const covLine = (cov.symbols && cov.symbols.length)
    ? `<div style="margin-top:8px;color:var(--muted);font-size:12px">覆盖：${esc((cov.symbols || []).join(", "))} · 轨：${esc((cov.tracks || []).join(", "))}</div>`
    : "";
  const err = s.error ? `<div style="margin-top:8px;color:var(--red);font-size:12px">${esc(s.error)}</div>` : "";
  const note = s.note ? `<div style="margin-top:8px;color:var(--muted);font-size:12px">${esc(s.note)}</div>` : "";
  return `<div class="panel" style="margin:0">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px">
      <b>服务器 canonical 闭合数据</b>${publicDataBadge(s.status)}
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px;font-size:12px;color:var(--muted)">
      ${rows.map(([l, v]) => `<div>${esc(l)}：${v}</div>`).join("")}
    </div>${covLine}${err}${note}
  </div>`;
}

function localSnapshotPanel(s) {
  const rows = [
    ["激活时间", esc(s.activated_at || "-")],
    ["snapshot hash", `<code>${esc(shortHash(s.snapshot_sha256))}</code>`],
    ["manifest hash", `<code>${esc(shortHash(s.manifest_sha256))}</code>`],
    ["文件数", s.n_files == null ? "-" : Number(s.n_files).toLocaleString()],
    ["总字节", s.total_bytes == null ? "-" : esc(fmtBytes(s.total_bytes))],
  ];
  const err = s.error ? `<div style="margin-top:8px;color:var(--red);font-size:12px">${esc(s.error)}</div>` : "";
  const note = s.note ? `<div style="margin-top:8px;color:var(--muted);font-size:12px">${esc(s.note)}</div>` : "";
  const detail = (s.status === "active")
    ? `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px;font-size:12px;color:var(--muted)">
        ${rows.map(([l, v]) => `<div>${esc(l)}：${v}</div>`).join("")}
      </div>`
    : "";
  return `<div class="panel" style="margin:0">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px">
      <b>本机不可变快照导入</b>${publicDataBadge(s.status)}
    </div>${detail}${err}${note}
  </div>`;
}

async function loadPublicDataStatus() {
  const host = $("#public-data-status");
  if (!host) return;
  try {
    const d = await api("/api/public-data-status");
    const server = d.server_canonical || {};
    const local = d.local_snapshot || {};
    const warns = (d.warnings || []).length
      ? `<div style="margin-top:10px;color:var(--amber);font-size:12px">${(d.warnings || []).map(w => `• ${esc(w)}`).join("<br>")}</div>`
      : "";
    const errs = (d.errors || []).length
      ? `<div style="margin-top:10px;color:var(--red);font-size:12px">${(d.errors || []).map(e => `• ${esc(e)}`).join("<br>")}</div>`
      : "";
    host.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:6px">
        <b>公开数据闭合 / 同步状态</b>
        <span class="badge" style="color:#8b949e;border:1px solid #8b949e;background:transparent">上下文：${esc(d.context || "-")}</span>
      </div>
      <div style="color:var(--muted);font-size:12px;margin-bottom:12px">${esc(d.context_note || "")}</div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px">
        ${serverCanonicalPanel(server)}${localSnapshotPanel(local)}
      </div>${warns}${errs}
      <div style="margin-top:12px;color:var(--muted);font-size:11px">${esc(d.note || "")}</div>`;
  } catch (e) {
    host.innerHTML = `<div class="empty" style="color:var(--red)">公开数据状态查询失败：${esc(e.message)}</div>`;
  }
}

async function loadCryptoData() {
  loadPublicDataStatus();
  try {
    const data = await api("/api/crypto-data-maturity");
    const cards = [
      ["总体状态", (CRYPTO_STATUS[data.status] || [data.status])[0], data.status === "ERROR" ? "neg" : ""],
      ["采集器在线", `${data.symbols_online}/${data.symbols_expected}`, data.symbols_online === data.symbols_expected ? "pos" : ""],
      ["有效完整日", `${data.effective_complete_days}/${data.days_required}`, ""],
      ["剩余天数", data.days_remaining, ""],
      ["5x", data.all_manifest_sufficient_for_evaluation ? "等待每日深审" : "数据锁定", ""],
      ["10x / 20x", "高分辨率锁定", ""],
      ["Alpha评估", data.alpha_evaluation === "OUT_OF_SCOPE" ? "本面板不运行" : data.alpha_evaluation, ""],
      ["本面板交易权限", data.trade_permission, data.trade_permission === "NONE" ? "pos" : "neg"],
    ];
    $("#crypto-data-cards").innerHTML = cards.map(([l, v, c]) =>
      `<div class="card"><div class="label">${esc(l)}</div><div class="value ${c}">${esc(v)}</div></div>`).join("");
    const pctDone = Math.max(0, Math.min(100, Number(data.effective_complete_days || 0) / Number(data.days_required || 90) * 100));
    $("#crypto-data-progress").innerHTML = `<h3>90个完整UTC自然日闸门</h3>
      <div style="height:12px;background:#21262d;border-radius:6px;overflow:hidden"><div style="height:100%;width:${pctDone.toFixed(2)}%;background:var(--blue)"></div></div>
      <div style="display:flex;justify-content:space-between;color:var(--muted);font-size:12px;margin-top:7px">
        <span>${Number(data.effective_complete_days || 0)} 天</span><span>剩余 ${Number(data.days_remaining || 0)} 天</span>
      </div><div style="color:var(--amber);font-size:12px;margin-top:9px">${esc(data.note || "")}</div>`;
    $("#crypto-data-symbols").innerHTML = (data.symbols || []).map(cryptoSymbolPanel).join("");
  } catch (e) {
    $("#crypto-data-cards").innerHTML = `<div class="empty" style="color:var(--red)">成熟度查询失败：${esc(e.message)}</div>`;
    $("#crypto-data-progress").innerHTML = "";
    $("#crypto-data-symbols").innerHTML = "";
  }
}

document.getElementById("crypto-data-refresh").onclick = loadCryptoData;
loaders["crypto-data"] = loadCryptoData;
