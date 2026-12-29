const $ = (s) => document.querySelector(s),
  main = $("main"),
  modal = $("dialog");
const h = (x) =>
  String(x ?? "—").replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const num = (x, n = 2) => (x == null ? "—" : Number(x).toFixed(n));
const pct = (x) => (x == null ? "—" : num(x * 100, 1) + "%");
const signed = (x) =>
  `<span class="${x > 0 ? "up" : x < 0 ? "down" : ""}">${x > 0 ? "+" : ""}${pct(x)}</span>`;
const btn = (a, v, c = "") =>
  `<button data-a="${h(a)}" class="${c}">${v}</button>`;
const line = (a, b) => `<div class="line"><h2>${a}</h2>${b}</div>`;
const metric = (a, b) => `<div><small>${a}</small><b>${b}</b></div>`;
const card = (s) => "<article>" + s + "</article>",
  empty = (s) => card("<p>" + s + "</p>");
const paths = [
  "M3 4h7v7H3zM14 4h7v7h-7zM3 15h7v6H3zM14 15h7v6h-7z",
  "M2 13h5l4-10 4 17 3-7h4",
  "M3 20V4m0 16h18M6 15l5-6 4 3 6-8",
  "M5 10a7 7 0 0 1 14 0v5l2 3H3l2-3zM10 21h4",
];
paths.unshift("M3 4H21V20H3Z M3 9H21 M8 13H16 M8 16H13");
paths[1] = "M20 8A9 9 0 1 1 16 4 M12 12L21 3 M16 12A4 4 0 1 1 12 8";
const tabs = ["今日", "雷达", "竞价", "持仓", "复盘"];
const labels = {
  ice: "冰点反转",
  crowd: "逆势抱团",
  relay: "强势接力",
  returning: "龙头回流",
};
let page = location.hash === "#events" ? 4 : location.hash === "#positions" ? 3 : 0,
  state,
  slot = "",
  key = localStorage.dragon || "",
  dragon = false,
  busy = false,
  timer;
function toast(s) {
  $("#toast").textContent = s;
  clearTimeout(timer);
  timer = setTimeout(() => ($("#toast").textContent = ""), 4300);
}
async function api(path, body) {
  const res = await fetch("/api/" + path, {
    method: body ? "POST" : "GET",
    headers: {
      Authorization: "Bearer " + key,
      "Content-Type": "application/json",
    },
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(10000),
  });
  if (res.status === 401) {
    logout();
    throw Error("访问密钥无效");
  }
  if (!res.ok)
    throw Error(
      res.status === 400 ? "请检查代码、价格范围或推送地址" : "服务暂不可用",
    );
  return res.json();
}
function logout() {
  document.title = "猎龙台登录";
  $("#desk").hidden=true;
  localStorage.removeItem("dragon");
  key = "";
  state = null;
  modal.close();
  $("nav").innerHTML = "";
  $("#notice").innerHTML = "";
  main.innerHTML = `<article class="login"><img src="/icon.svg" alt=""><h1>连接你的猎龙台</h1><p>输入访问密钥，或在已登录的网页中点「消息 → 配对安卓 App」，输入一次性配对码。密钥保存在此设备，请使用个人手机。</p><form id="login"><input aria-label="访问密钥" type="password" required autocomplete="current-password" placeholder="配对码或访问密钥"><button class="primary">进入工作台</button></form></article>`;
}
function selected() {
  if (slot) return state[slot];
  return ["0925", "live", "0940", "0935"]
    .map((k) => state[k])
    .find((s) => s?.date === state.date);
}
function ranked(s) {
  const open = s.slot === "0925",
    lag = (Date.parse(state.at) - Date.parse(s.at)) / 1000;
  const stale = !open && !s.replay && lag > 90;
  const mode =
    s.date !== state.date
      ? "历史快照 · 非今日信号"
      : s.replay
        ? "盘后回放 · 非当时发布"
        : stale
          ? "更新暂停 · 上次快照"
          : open
            ? "竞价定榜"
            : "滚动更新";
  return (
    '<div class="hero">' +
    line(open ? "竞价优先榜" : "盘中强度榜", "<small>" + mode + "</small>") +
    "<p>" +
    h(s.date) +
    " · " +
    h(s.at.slice(11, 19)) +
    "　有效 " +
    s.count +
    " / " +
    s.total +
    "</p>" +
    '<div class="bar"><i style="width:' +
    Math.round((100 * s.count) / s.total) +
    '%"></i></div>' +
    "<p>" +
    (open
      ? "看竞价放量、尾段抬价与买卖差，结合昨日连板。"
      : "看相对成交额、开盘后涨幅和高位承接。交易时段约 30 秒更新。") +
    " 分数为相对强度，非胜率。</p></div>" +
    (s.count < 0.9 * s.total
      ? '<div class="warning">竞价有效样本不足九成，仅展示通过质量检查的股票。</div>'
      : "") +
    card(
      line("观察名单", "<small>仅上涨股 · 最多 30 只</small>") +
        (s.rows
          .map(
            (r) =>
              '<button class="row" data-a="factor:' +
              r.rank +
              '"><em>' +
              r.rank +
              "</em><div><b>" +
              h(r.name) +
              "</b><small>" +
              h(r.ts_code.slice(0, 6)) +
              " · " +
              (r.locked
                ? "涨停难成交"
                : r.streak
                  ? "昨 " + r.streak + " 板"
                  : "昨未封板") +
              "</small></div><div><b>" +
              signed(r.gain) +
              "</b><small>" +
              num(r.px) +
              '</small></div><div><b class="gold">' +
              num(r.score, 1) +
              "</b><small>强度分</small></div></button>",
          )
          .join("") || "<p>暂无上涨候选</p>"),
    )
  );
}
function factor(s, r) {
  const open = s.slot === "0925";
  popup(
    r.name + " · " + r.ts_code,
    "<p>" +
      h(s.date) +
      " · " +
      (s.replay ? "盘后回放" : h(r.quote_time)) +
      "　强度 " +
      num(r.score, 1) +
      "</p>" +
      '<div class="metrics">' +
      metric(open ? "开盘涨幅" : "涨幅", signed(r.gain)) +
      metric(open ? "尾段抬价" : "开盘后", signed(open ? r.rush : r.drive)) +
      metric(
        open ? "盘口买卖差" : "距日内高点",
        signed(open ? r.imbalance : r.hold),
      ) +
      "</div>" +
      "<h3>怎么看这个排名</h3><p>" +
      (open
        ? "末段匹配额约为过去 20 日平均日成交额的 " +
          pct(r.activity) +
          "。抬价比较开盘价与 09:24 前最后有效报价，盘口差为正表示买方相对更强。早段撤量、尾段回落都值得警惕。"
        : "当前成交额占过去 20 日平均日成交额的 " +
          pct(r.activity) +
          "。开盘后持续走高、离日内高点较近的股票排名更高。注意冲高回落。") +
      "</p><p>昨日连板 " +
      r.streak +
      "。" +
      (r.locked ? "已涨停，可能无法成交。" : "") +
      "事件风险未核全，排名不代表买入指令。</p>" +
      btn("edit:" + r.ts_code, "加入盯盘", "primary"),
  );
}

function board() {
  let snap = selected(),
    m = snap?.mood;
  const top =
    '<div class="tabs slots">' +
    ["0925", "live", "0935", "0940"]
      .map((k) =>
        btn(
          "slot:" + k,
          k === "live" ? "全天" : "09:" + k.slice(2),
          (snap?.slot || slot || "0925") === k ? "on" : "",
        ),
      )
      .join("") +
    "</div>";
  if (snap && ["0925", "live"].includes(snap.slot)) return top + ranked(snap);
  if (!snap)
    return (
      top +
      empty(
        "暂无选股快照。交易日 09:25 竞价定榜，09:35 和 09:40 模型复核，全天榜在连续交易时段更新。",
      )
    );
  let rows = [...snap.rows];
  if (dragon) rows.sort((a, b) => b.est_multi - a.est_multi);
  return (
    top +
    `<p>${h(snap.date)} · ${snap.date === state.date ? "当日快照" : "历史快照，非今日信号"} · 版本 ${h(snap.release.slice(-6))}</p>
 <div class="hero">${line("短线情绪", "<small>候选 " + rows.length + " 只</small>")}
 <span class="big gold">${num(m.mood, 1)}</span> <small style="display:inline">/ 100</small><div class="bar"><i style="width:${Math.min(100, Math.max(0, m.mood))}%"></i></div>
 <div class="metrics">${metric("上涨占比", pct(m.breadth)) + metric("昨日板溢价", signed(m.premium)) + metric("竞价合格", pct(m.coverage))}</div></div>` +
    (!snap.complete && !snap.mood.free
      ? '<div class="warning">竞价覆盖不足或采集缺轮，暂停买入观察提醒。</div>'
      : "") +
    card(
      '<div class="tabs">' +
        btn("normal", "综合排名", dragon ? "" : "on") +
        btn("dragon", "妖股雷达", dragon ? "on" : "") +
        "</div><p>" +
        (dragon
          ? "按三板估计降序，左侧保留综合名次"
          : "按模型综合分排序，点击查看依据") +
        "</p><div>" +
        rows
          .map(
            (r) =>
              `<button class="row" data-a="row:${r.rank}"><em>${r.rank}</em><div><b>${h(r.name)}</b><small>${h(r.ts_code.slice(0, 6))} · ${h(r.theme || "未分类")}</small></div><div><b>${signed(r.gain)}</b><small>${num(r.px)}</small></div><div><b class="gold">${pct(dragon ? r.est_multi : r.est_seal)}</b><small>${dragon ? "三板" : "封板"}估计</small></div></button>`,
          )
          .join("") +
        (rows.length ? "" : "没有符合条件的候选") +
        "</div>",
    )
  );
}
function popup(title, text) {
  modal.innerHTML = line(h(title), btn("close", "关闭")) + text;
  if (!modal.open) modal.showModal();
}
function detail(r) {
  popup(
    r.name + " · " + r.ts_code,
    `<p>${selected().date} · ${selected().slot} 快照　综合第 ${r.rank} 名</p>
 <div class="metrics">${metric("封板估计", pct(r.est_seal)) + metric("炸板估计", pct(r.est_broken)) + metric("三板估计", pct(r.est_multi))}</div>
 <h3>入选依据</h3><p>${r.tracks
   .split(",")
   .map((k) => labels[k])
   .join(
     " · ",
   )}　${h(r.theme || "未分类")}<br>早盘涨幅 ${signed(r.gain)}，相对市场中位数 ${signed(r.relative)}，开盘后涨幅变化 ${signed(r.bounce)}。</p>
 <h3>集合竞价</h3><p>${r.quality ? "尾段抬升 " + signed(r.rush) + "，匹配量对数增幅 " + num(r.expansion) + "，买卖失衡 " + num(r.imbalance) : "个股竞价未通过覆盖与开盘价核验"}</p>
 <h3>风险与复盘</h3><p>${h(r.warnings || "未触发已有风险规则")} · ${r.quote_ok ? "采集时卖一有报价" : "无法确认卖一可成交"}。预测并非实际成交。${h(r.lesson)}</p>
 ${btn("edit:" + r.ts_code, "设置价格提醒", "primary")}`,
  );
}
function auction() {
  return (state["0925"] ? ranked(state["0925"]) : empty("尚无 09:25 观察榜")) + auctionBody();
}
function auctionBody() {
  const a = state.auction;
  if (!a) return "<h1>集合竞价</h1>" + empty("等待交易日 09:15 开始录制。");
  const rounds = a.rounds,
    ok = Object.values(rounds).filter((r) => r.ok).length;
  let dots = "";
  for (
    let s = 0;
    s <= 606;
    s += s < 300 ? 30 : s < 540 ? 10 : s < 600 ? 3 : 2
  ) {
    let k =
      "09" + String(15 + Math.floor(s / 60)) + String(s % 60).padStart(2, "0");
    dots += `<i title="${k}" class="${!rounds[k] ? "" : rounds[k].ok ? "yes" : "no"}"></i>`;
  }
  return (
    `<h1>集合竞价</h1><div class="hero">${line(h(a.date) + (a.date === state.date ? " · 采集进度" : " · 历史录盘"), "<small>09:15 – 09:25</small>")}<span class="big gold">${ok}</span> / 58 轮合格<div class="dots">${dots}</div><small>绿色合格 · 红色异常 · 灰色尚无记录</small><p>最近一轮新鲜行情 ${Object.values(rounds).at(-1)?.fresh ?? 0} 只</p></div>` +
    card(
      "<h2>撮合前匹配量前列</h2><p>零售行情代理，买一价及匹配量仅作观察。未匹配差为买二量减卖二量。</p>" +
        a.leaders
          .map(
            (r) =>
              `<section><div>${h(r.name)}<small>${h(r.quote_time.slice(-6))}</small></div><div>${signed(r.gap)}<small>${num(r.bid1)} 元</small></div><div>${num(r.matched / 10000, 1)} 万股<small>差 ${num(r.net / 10000, 1)} 万股</small></div></section>`,
          )
          .join(""),
    )
  );
}
function rules() {
  return (
    "<h1>持仓与盯盘</h1>" + lotsCard() +
    card(
      line("我的提醒", btn("edit:", "＋ 新增")) +
        "<p>交易时段约每 15 秒检查，10:10 至 14:30 只记录不通知，买入、止损达到或低于设定价时提示，止盈达到或高于设定价提示。每种条件每个交易日每个价位提醒一次。</p>" +
        (state.rules || [])
          .map((r) => {
            const q = state.watch?.quotes.find((i) => i.code === r.code);
            return `<section><div>${h(r.code)}　${num(q?.price)}<small>${h(q?.at || "等待新鲜报价")}</small><small>买 ${num(r.buy)}　止损 ${num(r.stop)}　止盈 ${num(r.take)}</small></div>${btn("edit:" + r.code, "编辑")}</section>`;
          })
          .join(""),
    ) +
    empty(
      "入选观察需满足综合前三、正收益预测、有效竞价与卖一报价、无风险拦截。自定价格提醒独立运行。均不自动下单。",
    )
  );
}
function edit(code) {
  const r = state.rules?.find((x) => x.code === code);
  popup(
    "价格提醒",
    `<form id="rule"><label>沪深主板代码<input id="code" inputmode="numeric" required pattern="[0-9]{6}" placeholder="六位代码" value="${h(code.slice(0, 6))}" ${r ? "readonly" : ""}></label>` +
      ["buy", "stop", "take"]
        .map(
          (k, i) =>
            `<label>${["买入观察 ≤", "止损观察 ≤", "止盈观察 ≥"][i]}<input id="${k}" type="number" min="0.01" step="0.01" inputmode="decimal" value="${r?.[k] ?? ""}" placeholder="可留空"></label>`,
        )
        .join("") +
      '<button class="primary">保存到云端</button></form>' +
      (r ? btn("remove:" + code, "删除提醒") : ""),
  );
}
function events() {
  const s = state.sync;
  return (
    "<h1>复盘与消息</h1>" +
    card(line("历史买入拆解",btn("hold","打开"))+'<p>旧策略 · 129 笔模拟买入，99 笔未成交</p><a class="research" href="/desk/">打开完整研究工作台　›</a>') +
    card(
      (/DragonAndroid/.test(navigator.userAgent)
        ? "<h2>通知盯盘</h2><p>点顶部闹钟图标，允许通知后开启。每次最长 170 分钟，下午开盘前请再次开启。需保持 Tailscale 在线。</p>"
        : line(
        "锁屏通知",
        btn("push", state.subscribed ? "重新绑定并测试" : "开启并测试"),
      ) +
        "<p>仅绑定一台手机。请先将网页加入主屏幕，在独立窗口授权通知。已提交不代表手机已收到。</p>" +
        (state.subscribed ? btn("unpush", "解除绑定") : "")) +
        "<p>同步 · " +
        h(s?.status || "等待中") +
        " " +
        h(s?.through || s?.table || "") +
        "<br>任务心跳 · " +
        h(state.worker?.slice(0, 19)) +
        "</p>" +
        "<p>实时来源 · 腾讯行情，付费更新已关闭" +

        "<br>盘前特征 · " + h(state.prepared || "未就绪") + " " +
        (state.prepared_kind === "full" ? "完整模型" : state.prepared_kind === "lite" ? "观察模型" : "") +
        "<br>09:25 和全天为观察排名，09:35 / 09:40 为模型排名。</p>" +
        btn("app-pair", "配对安卓 App", "primary") + btn("logout", "退出登录"),
    ) +
    card(
      "<h2>最近记录</h2>" +
        state.events
          .map(
            ([ts, msg, status]) =>
              `<section><div>${h(msg)}<small>${new Date(ts * 1000).toLocaleString("zh-CN", { timeZone: "Asia/Shanghai" })} · ${{ queued: "等待推送", local: "仅站内", sent: "已提交", expired: "已过期", failed: "推送失败" }[status]}</small></div></section>`,
          )
          .join(""),
    )
  );
}
function render() {
  $("#desk").hidden=page===0;
  $("#clock").textContent = "沪深 · " + state.at.slice(11, 19);
  let stale =
    !state.worker ||
    (Date.parse(state.at) - Date.parse(state.worker) > 90000 &&
      Date.parse(state.at) - (Date.parse(state.auction?.at) || 0) > 90000);
  let issues = [
    page !== 0 && state.sync?.free
      ? "观察榜 · 减持、解禁等风险未核全，模型买入提醒停用"
      : "",
    stale ? "云端任务未就绪或心跳中断" : "",
    !state.sync?.ok
      ? "同步未就绪 · " +
        (state.sync?.table || "") +
        " " +
        (state.sync?.status || "")
      : "",
  ].filter(Boolean);
  $("#notice").innerHTML = issues.length
    ? '<div class="warning">' + h(issues.join(" / ")) + "</div>"
    : "";
  $("nav").innerHTML = tabs
    .map((t, i) =>
      btn(
        "page:" + i,
        `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="${paths[i]}"/></svg>${t}`,
        page === i ? "on" : "",
      ),
    )
    .join("");
  main.innerHTML =
    [windowToday, board, auction, rules, events][page]() +
    '<p class="muted">北京时间 · 研究观察 · 无下单权限</p>';
}
async function refresh() {
  if (!key) return logout();
  if (busy) return;
  busy = true;
  try {
    const previous = state,
      next = await api("state");
    if (!key) return;
    state = next;
    document.title = "猎龙台";
    localStorage.dragon = key;
    if (!previous || previous.date !== next.date) slot = "";
    render();
  } catch (e) {
    $("#notice").innerHTML =
      '<div class="warning">连接失败，当前内容可能过期。' +
      h(e.message) +
      "</div>";
  } finally {
    busy = false;
  }
}
async function push() {
  if (!state.public || !window.PushManager || !window.Notification)
    throw Error("推送未就绪，请检查 HTTPS、主屏幕安装和服务配置");
  if ((await Notification.requestPermission()) !== "granted")
    throw Error("未获得通知权限");
  const reg = await navigator.serviceWorker.ready;
  const old = await reg.pushManager.getSubscription();
  if (old) await old.unsubscribe();
  const sub = await reg.pushManager.subscribe({
    userVisibleOnly: true,
    applicationServerKey: state.public,
  });
  await api("push", sub.toJSON());
  toast("已提交测试，请核对手机通知");
}
document.addEventListener("click", async (e) => {
  let b = e.target.closest("[data-a]");
  if (!b) return;
  let [a, x] = b.dataset.a.split(":");
  try {
    if (a === "close") return modal.close();
    if (a === "window") return windowInfo(x);
    if (a === "lot") return lotEditor(x);
    if (a === "hold") return await holdReview();
    if (a === "history") return await windowHistory();
    if (a === "snapshot") return await windowHistory(x.slice(0,8),x);
    if (a === "lookup") return await windowHistory($("#historyDay").value.replaceAll("-",""));
    if (a === "page") {
      page = +x;
      if (page === 1) {slot = state["0940"]?.date===state.date ? "0940" : state["0935"]?.date===state.date ? "0935" : "live";dragon = slot !== "live";}
      scrollTo(0, 0);
    }
    if (a === "slot") {
      slot = x;
      dragon = page===1 && ["0935","0940"].includes(x);
    }
    if (a === "dragon" || a === "normal") dragon = a === "dragon";
    if (a === "factor")
      return factor(
        page===2 ? state["0925"] : selected(),
        (page===2 ? state["0925"] : selected()).rows.find((r) => r.rank == x),
      );
    if (a === "row") return detail(selected().rows.find((r) => r.rank == x));
    if (a === "edit") return edit(x);
    if (a === "remove") {
      await api(
        "rules",
        state.rules.filter((r) => r.code !== x),
      );
      modal.close();
      return refresh();
    }
    if (a === "push") {
      await push();
      return refresh();
    }
    if (a === "unpush") {
      await api("push", {});
      return refresh();
    }
    if (a === "app-pair") {
      const result = await api("app-pair", {});
      return popup("安卓配对", "<p>在自己的猎龙台 App 登录页输入以下配对码。仅限一次，5 分钟有效，请勿转发。</p><h2>" + h(result.code) + "</h2>");
    }
    if (a === "logout") {
      if (state.subscribed && confirm("同时解除锁屏通知绑定？"))
        await api("push", {});
      return logout();
    }
    render();
  } catch (e) {
    toast(e.message);
  }
});
document.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (e.target.id === "lotForm") return;
  if (e.target.id === "login") {
    const value = e.target.querySelector("input").value.trim();
    if (/^[a-f0-9]{16}$/i.test(value)) return start(value.toUpperCase());
    key = value;
    return refresh();
  }
  const c = $("#code").value,
    code = c + (c.startsWith("60") ? ".SH" : ".SZ"),
    rule = { code };
  for (let k of ["buy", "stop", "take"])
    rule[k] = $("#" + k).value ? +$("#" + k).value : null;
  try {
    await api("rules", [
      ...(state.rules || []).filter((r) => r.code !== code),
      rule,
    ]);
    modal.close();
    toast("提醒已保存");
    await refresh();
  } catch (e) {
    alert(e.message);
  }
});
if ("serviceWorker" in navigator)
  navigator.serviceWorker
    .register("/sw.js")
    .catch(() => toast("推送组件注册失败"));
$("#refresh").onclick = refresh;
setInterval(() => {
  if (key && !document.hidden && !modal.open) refresh();
}, 10000);
async function start(short) {
  if (short || location.hash.startsWith("#pair=")) {
    const code = short || location.hash.slice(6);
    history.replaceState(null, "", location.pathname);
    try {
      const res = await fetch("/pair", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code }),
      });
      if (!res.ok) throw Error();
      key = (await res.json()).key;
    } catch {
      toast("配对码失效，请重新生成");
    }
  }
  await refresh();
}
start();
