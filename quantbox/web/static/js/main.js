/* ---------- 引导: 初始加载 + 每日数据准备 + 自动刷新 ---------- */
// 各页面的 loadXxx 已在各 js/*.js 中挂入 loaders{} (api.js 预声明)。
// 公网只读入口(QB_PUBLIC, 见 api.js)只有模拟交易页: 不跑 qbBootFull, 不起任何定时器。

// 每天只自动运行 PIT + 事件快照；选股/回测/ML/校准全部留在任务中心手动触发。
// 早于15:40时不记已触发，页面保持打开会在收盘后自动补跑。
async function maybePrepareDailyData() {
  if (QB_PUBLIC) return;
  const now = new Date();
  const today = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
  if (localStorage.getItem("startup_data_trigger_date") === today) return;
  try {
    const chk = await api("/api/startup-data/check");
    if (!chk.eligible) return;
    if (!chk.due || !chk.due.length) {
      localStorage.setItem("startup_data_trigger_date", today);
      return;
    }
    const labels = chk.due.map(d => d.label).join("、");
    console.log(`[每日数据准备] 触发: ${labels}`);
    const response = await fetch("/api/startup-data/trigger", {method: "POST"});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const result = await response.json();
    // 请求成功后才记今天已触发；网络瞬断时页面会继续重试，任务自身失败则改由任务中心手动重跑。
    if ((result.triggered || []).length || result.reason === "complete") {
      localStorage.setItem("startup_data_trigger_date", today);
    }
  } catch (e) { /* 静默: 数据准备失败不阻塞浏览 */ }
}

function qbBootFull() {
  loadCockpit();  // 首页(决策驾驶舱)立即加载

  maybePrepareDailyData();
  setInterval(maybePrepareDailyData, 60000);

  // cockpit/overview/orders 每 15 秒自动刷新; 其余页面切换时才加载
  setInterval(() => {
    const active = document.querySelector("#nav button.active");
    if (!active) return;
    const page = active.dataset.page;
    // 一级 tab 下可能是子页, 取实际 active 的子页 loader
    const subActive = document.querySelector(".subnav button.active");
    const loaderKey = subActive ? subActive.dataset.page : page;
    if (loaderKey === "cockpit" || loaderKey === "overview" || loaderKey === "orders" || loaderKey === "crypto-data" || loaderKey === "crypto-radar") loaders[loaderKey]?.();
    loadAlertBar();  // 提醒条每次刷新
    $("#refresh-hint").textContent = "更新于 " + new Date().toLocaleTimeString();
  }, 15000);
  $("#refresh-hint").textContent = "更新于 " + new Date().toLocaleTimeString();

  // 提醒条: 立即加载一次
  loadAlertBar();

  // 数据源健康徽章: 立即加载 + 每 30 秒刷新
  loadHealthBadge();
  setInterval(loadHealthBadge, 30000);
}

if (!QB_PUBLIC) qbBootFull();
