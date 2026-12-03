/* ---------- 市场结构简报（只读状态分位数，不构成交易建议） ---------- */

function cmsStatusBadge(status) {
  const map = {
    ok: ["已生成", "#3fb950"],
    stale: ["已过期", "#d29922"],
    absent: ["尚无简报", "#8b949e"],
    invalid: ["无效", "#f85149"],
  };
  const item = map[status] || [status || "未知", "#8b949e"];
  return `<span class="badge" style="color:${item[1]};border:1px solid ${item[1]};background:transparent">${esc(item[0])}</span>`;
}

function cmsPctile(v) {
  return v == null || isNaN(v) ? "-" : Number(v).toFixed(1) + "%";
}

function cmsNum(v, d) {
  return v == null || isNaN(v) ? "-" : Number(v).toFixed(d);
}

async function loadCryptoMarketStructure() {
  const cards = $("#cms-cards");
  const warn = $("#cms-warnings");
  const table = $("#cms-table");
  const oi = $("#cms-oi");
  const meta = $("#cms-meta");
  const disc = $("#cms-disclaimer");
  if (!cards) return;
  try {
    const d = await api("/api/crypto-market-structure");
    const brief = d.brief || {};
    const disp = brief.basis_dispersion || {};
    const extremes = brief.funding_extremes_abs_z_ge_2 || [];
    const quads = brief.oi_quadrants_display_only || [];
    disc.textContent = brief.disclaimer || "本简报不构成交易信号。这里只有状态分位数，没有方向建议。";
    cards.innerHTML = [
      ["状态", cmsStatusBadge(d.status)],
      ["快照时点", esc(brief.as_of || "-")],
      ["截面离散度", cmsNum(disp.cross_z_std, 4)],
      ["离散度历史分位", cmsPctile(disp.cross_z_std_pctile)],
      ["截面币数", String(disp.n_symbols_in_cross_section ?? disp.n_symbols_with_z ?? "-")],
      ["资金费 |z|≥2", String(extremes.length)],
    ].map(([k, v]) => `<div class="card"><div class="label">${esc(k)}</div><div class="value" style="font-size:16px">${v}</div></div>`).join("");

    const staleInputs = brief.stale_inputs || {};
    const staleRows = (staleInputs.stale || []).slice(0, 12);
    const missingRows = (staleInputs.missing || []).slice(0, 12);
    const warnings = [...(d.warnings || []), ...(d.errors || [])];
    if (staleInputs.n_stale || staleInputs.n_missing || warnings.includes("stale_inputs")) {
      warnings.push(
        `输入落后：${staleInputs.n_stale || 0} 条超 ${staleInputs.threshold_hours || 36}h，`
        + `缺失 ${staleInputs.n_missing || 0}；快照壁钟龄 ${d.as_of_age_hours == null ? "-" : d.as_of_age_hours + "h"}`,
      );
    }
    if (staleInputs.oi_stream_gone) warnings.push("rubik OI 整条流缺失（滑窗数据，断了不可回补）");
    if (disp.note) warnings.push(`截面读数：${disp.note}`);
    const universe = staleInputs.expected_universe || {};
    if ((universe.absent_ccys || []).length) {
      warnings.push(`声明宇宙缺目录（${universe.absent_ccys.length}）：${esc(universe.absent_ccys.join("、"))}`);
    }
    const collector = brief.collector_status || {};
    if (collector.n_not_ready) {
      warnings.push(`采集器未就绪（${collector.n_not_ready}）：${esc((collector.ccys_not_ready || []).join("、"))}`);
    }
    warn.innerHTML = warnings.length
      ? `<div class="panel" style="color:var(--amber)">${warnings.map(x => `• ${esc(x)}`).join("<br>")}`
        + (staleRows.length
          ? `<table style="font-size:12px;margin-top:8px"><tr><th class="left">币</th><th>流</th><th>落后小时</th><th>判据</th></tr>`
            + staleRows.map(r => `<tr><td class="left">${esc(r.ccy)}</td><td>${esc(r.stream)}</td><td>${cmsNum(r.hours_behind, 1)}</td><td>${
              r.criterion === "daily_bucket"
                ? esc(`日历桶 ${r.days_behind}>${r.max_days_behind} 天`)
                : esc(`>${r.threshold_hours ?? staleInputs.threshold_hours}h`)
            }</td></tr>`).join("")
            + `</table>`
          : "")
        + (missingRows.length
          ? `<div style="margin-top:8px">缺失输入（${staleInputs.n_missing}）：`
            + missingRows.map(r => esc(`${r.ccy}/${r.stream}`)).join("、")
            + (staleInputs.n_missing > missingRows.length ? " …" : "") + `</div>`
          : "")
        + `</div>`
      : "";

    const high = disp.most_stretched_high || {};
    const low = disp.most_stretched_low || {};
    const extremeRows = extremes.slice(0, 20).map(r =>
      `<tr><td class="left">${esc(r.ccy)}</td><td>${cmsNum(r.funding_z, 2)}</td><td>${cmsPctile(r.funding_pctile)}</td></tr>`
    ).join("");
    table.innerHTML = `<table style="font-size:12px">
      <tr><th class="left">截面端点</th><th>币</th><th>z</th></tr>
      <tr><td class="left">最高</td><td class="left">${esc(high.ccy || "-")}</td><td>${cmsNum(high.z, 4)}</td></tr>
      <tr><td class="left">最低</td><td class="left">${esc(low.ccy || "-")}</td><td>${cmsNum(low.z, 4)}</td></tr>
    </table>
    <h4 style="margin:16px 0 8px">资金费极端度（|z|≥2，只读）</h4>
    ${extremes.length
      ? `<table style="font-size:12px"><tr><th class="left">币</th><th>funding z</th><th>分位</th></tr>${extremeRows}</table>`
      : `<div class="empty">当前没有 |z|≥2 的币</div>`}`;

    const qLabel = {
      oi_up_price_up: "OI↑ 价格↑",
      oi_up_price_down: "OI↑ 价格↓",
      oi_down_price_up: "OI↓ 价格↑",
      oi_down_price_down: "OI↓ 价格↓",
    };
    oi.innerHTML = quads.length
      ? `<table style="font-size:12px"><tr>
          <th class="left">币</th><th>OI 7日</th><th>价格 7日</th><th>象限</th>
        </tr>${quads.map(r => `<tr>
          <td class="left">${esc(r.ccy)}</td>
          <td>${r.oi_chg_7d_pct == null ? "-" : fmt(r.oi_chg_7d_pct, 2) + "%"}</td>
          <td>${r.price_chg_7d_pct == null ? "-" : fmt(r.price_chg_7d_pct, 2) + "%"}</td>
          <td>${esc(qLabel[r.quadrant] || r.quadrant || "-")}</td>
        </tr>`).join("")}</table>`
      : `<div class="empty">暂无 OI 象限（数据不足或尚未采集）</div>`;

    meta.innerHTML = [
      `制品年龄：${d.age_hours == null ? "-" : d.age_hours + " 小时"}`,
      `快照壁钟龄：${d.as_of_age_hours == null ? "-" : d.as_of_age_hours + " 小时"}`,
      disp.cross_section_ts
        ? `截面时点：${esc(disp.cross_section_ts)}（龄 ${cmsNum(disp.cross_section_age_hours, 1)}h`
          + `，入选 ${esc(String(disp.n_symbols_in_cross_section ?? "-"))}`
          + `${disp.cross_z_std == null ? "；超龄，未给读数" : ` / 落后 ${esc(String(disp.n_symbols_lagging_cross_section ?? "-"))}；离散度与其分位同源于此时点`}）`
        : `截面时点：-（无同时点截面）`,
      `z 口径：${esc(String((disp.z_formula || {}).definition || "-"))}`
        + `（热身 ${esc(String((disp.z_formula || {}).min_history_rows ?? "-"))} 根 / ddof=${esc(String((disp.z_formula || {}).ddof ?? "-"))}`
        + `，展示口径，与冻结研究特征不同源）`,
      `输入对齐：${staleInputs.inputs_aligned ? "是" : "否"}（覆盖 ${esc((staleInputs.streams_tracked || []).join("/")) || "-"}`
        + `；OI 覆盖 ${esc(String((staleInputs.oi_coverage || {}).n_with_oi ?? "-"))}/${esc(String((staleInputs.oi_coverage || {}).n_expected ?? "-"))} 币）`,
      `声明宇宙：${esc(String(universe.n_present ?? "-"))}/${esc(String(universe.n_expected ?? "-"))} 在盘`
        + `${(universe.unexpected_ccys || []).length ? `，另有 ${universe.unexpected_ccys.length} 个展示币（不参与判定）` : ""}`
        + `；指纹 ${esc(String(universe.fingerprint || "-").slice(0, 12))}`,
      `采集器：未就绪 ${esc(String(collector.n_not_ready ?? "-"))}（读采集器自述制品，非文件时间推断）`,
      `payload：${esc((brief.payload_sha256 || "").slice(0, 16) || "-")}`,
      `语义：${esc((d.semantics && d.semantics.label) || "只读状态分位数，不构成交易建议")}`,
    ].join("<br>");
  } catch (e) {
    cards.innerHTML = `<div class="card"><div class="label">状态</div><div class="value" style="font-size:16px">读取失败</div></div>`;
    warn.innerHTML = `<div class="panel" style="color:var(--red)">${esc(e.message || e)}</div>`;
  }
}

loaders["crypto-market-structure"] = loadCryptoMarketStructure;
document.getElementById("cms-refresh")?.addEventListener("click", loadCryptoMarketStructure);
