"use strict";
const $ = (s) => document.querySelector(s),
  body = $("#body"),
  tools = $("#tools"),
  modal = $("dialog");
const h = (v) =>
  String(v ?? "—").replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const num = (n, d = 2) =>
  n == null
    ? "—"
    : Number(n).toLocaleString("zh-CN", {
        minimumFractionDigits: d,
        maximumFractionDigits: d,
      });
const pct = (n, d = 1, sign = false) =>
  n == null ? "—" : (sign && n > 0 ? "+" : "") + num(100 * n, d) + "%";
const color = (n) => (n > 0 ? "up" : n < 0 ? "down" : ""),
  change = (n) => `<span class="${color(n)}">${pct(n, 2, true)}</span>`;
const date = (s) =>
  s ? s.slice(0, 4) + "-" + s.slice(4, 6) + "-" + s.slice(6) : "—";
const money = (v) =>
  v == null
    ? "—"
    : v >= 1e8
      ? num(v / 1e8) + "亿"
      : v >= 1e4
        ? num(v / 1e4) + "万"
        : num(v, 0);
const ico = {
  home: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  dragon: "M12 2l3 7 7-3-3 10-7 6-7-6L2 6l7 3z M7 12l3 2m7-2-3 2",
  tape: "M3 20V8m6 12V4m6 16v-8m6 8V2",
  timing: "M4 6h15l-4-4m4 16H4l4 4M19 6l-4 4M4 18l4-4",
  lab: "M8 3h8m-6 0v7L3 20q0 1 2 1h14q2 0 2-1l-7-10V3M7 15h10",
  learn: "M12 6Q6 2 2 5v14q5-3 10 1 5-4 10-1V5q-5-3-10 1v14",
  data: "M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0",
  watch: "M12 3l3 6 7 1-5 5 1 7-6-4-6 4 1-7-5-5 7-1z",
  refresh: "M20 11a8 8 0 1 0-2 6M20 4v7h-7",
  live: "M2 12h5l3-8 4 16 3-8h5",
  history: "M3 10a9 9 0 1 1 1 7M3 4v6h6m3-3v6l4 2",
  next: "M9 5l7 7-7 7",
  prev: "M15 5l-7 7 7 7",
};
const icon = (k) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${ico[k]}"/></svg>`;
const pages = {
  home: "选股工作台",
  live: "实时选股",
  dragon: "妖股雷达",
  tape: "集合竞价",
  watch: "我的自选",
  timing: "买卖复盘",
  lab: "策略实验室",
  learn: "选股课堂",
  data: "数据中心",
};
const tracks = {
  all: "全部",
  ice: "冰点反转",
  crowd: "逆势抱团",
  relay: "主线接力",
  returning: "龙回头",
};
const titles = {
  baseline: "原版基准",
  hold: "动态连板续持",
  ice: "冰点反转",
  crowd: "逆势抱团",
  relay: "主线接力",
  returning: "龙回头",
  balanced: "综合优选",
  early: "低涨幅提前买",
  reversal: "反转优选",
  pursuit: "强势追踪",
  later: "09:40 优选",
  no_l2: "去竞价对照",
  pair: "同档双候选",
  both: "双时间点",
  strict: "完整竞价",
  impulse: "竞价抬升",
  impulse40: "尾段确认 09:40",
  soft: "宽松竞价",
  hard: "严格竞价",
  plain: "无竞价门槛",
  fast: "未封早退",
  recovery: "冰点修复",
  recovery40: "冰点修复 09:40",
  deep: "深度冰点",
  shallow: "浅度冰点",
  recovery_no_l2: "修复去竞价",
  execution: "成交与题材确认",
  filtered: "排雷不递补",
  breadth20: "市场宽度 20%",
};
const title = (k) =>
  titles[k] || (k.endsWith("_only") ? titles[k.slice(0, -5)] + " · 独立" : k);
let page = "home",
  dt = "",
  slot = "0935",
  tab = "all",
  search = "",
  selected = "",
  sort = "rank",
  dir = 1,
  rev = 0,
  health = {},
  names = {},
  calendar = [],
  dayData = {},
  session = {},
  ticks = {},
  account = "hold",
  condition = "normal",
  old = false,
  lesson = "ice",
  report,
  trial,
  cache = {},
  rowset = [],
  favs = new Set(JSON.parse(localStorage.getItem("favs") || "[]")),
  timer,
  auto = false,
  liveRows = [],
  captureSlot = "",
  sessionMode = "main",
  logDay = "",
  attempt = "";
const name = (c) => h(names[c] || c),
  code = (c) => h(c?.split(".")[0]),
  tag = (t) => `<span class="tag ${t}">${tracks[t]}</span>`;
const empty = (s = "暂无记录") => `<div class="empty">${h(s)}</div>`;
const btn = (action, label, cls = "") =>
  `<button data-act="${action}" class="${cls}">${label}</button>`;
const tabs = (a, obj, cur) =>
  `<div class="tabs">${Object.entries(obj)
    .map(([k, v]) => btn(a + ":" + k, v, k === cur ? "on" : ""))
    .join("")}</div>`;
const bar = (t, actions = "") =>
  `<div class="bar"><h2 class="titleline">${t}</h2><div class="actions">${actions}</div></div>`;
const panel = (t, html, a = "") =>
  `<div class="card">${bar(t, a)}${html}</div>`;
const metric = (t, n, sub = "", vis = "") =>
  `<article><div class="muted">${t}</div><strong>${n}</strong><small>${sub}</small>${vis}</article>`;
const stats = (...a) => `<div class="stats">${a.join("")}</div>`;
const table = (heads, html, id = "") =>
  `<div class="tablebox" id="${id}"><table><thead><tr>${heads.map((x) => "<th>" + x + "</th>").join("")}</tr></thead><tbody>${html}</tbody></table>${html ? "" : empty()}</div>`;
const option = (k, v, current) =>
  `<option value="${h(k)}" ${k === current ? "selected" : ""}>${h(v)}</option>`;
function toast(s) {
  let t = $("#toast");
  t.textContent = s;
  t.style.display = "block";
  clearTimeout(timer);
  timer = setTimeout(() => (t.style.display = "none"), 4100);
}
const shared=location.pathname.startsWith("/desk/");
let profile={};
async function syncProfile(change={}){
  if(!shared)return;
  profile=await api("profile",change);
  favs=new Set(profile.favs||[]);
}
function note(k){return shared?profile[k]:localStorage.getItem(k)}
async function saveNote(key,value){
  if(shared)return syncProfile({key,value});
  if(value==null)localStorage.removeItem(key);
  else localStorage.setItem(key,value);
}
async function api(cmd, params = {}) {
  let r = await fetch(shared?"/api/desk":"/api", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(shared?{Authorization:"Bearer "+localStorage.dragon}:{"X-Session": $("meta[name=token]").content}),
    },
    body: JSON.stringify({ cmd, ...params }),
  });
  if(shared && r.status===401){location.replace("/");throw Error("请重新登录")}
  if (!r.ok) throw Error("服务连接异常，请重新打开猎龙台");
  const o = await r.json();
  if (o.error) throw Error(o.error);
  return o.data;
}
const get = async (cmd, params = {}) => {
  let k = cmd + JSON.stringify(params);
  if (!cache[k]) {
    if (Object.keys(cache).length > 18) cache = {};
    cache[k] = await api(cmd, params);
  }
  return cache[k];
};
setInterval(
  () => api("ping").catch(() => ($("#status").textContent = "连接中断")),
  30000,
);
function chrome() {
  $(".unified").hidden=!shared;
  $("nav").innerHTML = Object.entries(pages)
    .map(
      ([k, t]) =>
        (k === "home"
          ? "<label>市场观察</label>"
          : k === "timing"
            ? "<label>研究与学习</label>"
            : k === "data"
              ? "<label>系统</label>"
              : "") +
        `<button title="${t}" data-act="nav:${k}" class="${k === page ? "on" : ""}">${icon(k)}${t}</button>`,
    )
    .join("");
  $("h1").innerHTML = pages[page];
  let history = ["home", "dragon", "tape", "learn"].includes(page);
  tools.innerHTML =
    (history
      ? `<span class="tag badge">历史回放</span>${tabs("slot", { "0935": "09:35", "0940": "09:40" }, slot)}<div class="flex">${btn("previous", icon("prev"), "ghost")}<select id="dates" aria-label="历史交易日">${[
          ...calendar,
        ]
          .reverse()
          .map((x) => option(x, date(x), dt))
          .join("")}</select>${btn("next", icon("next"), "ghost")}</div>`
      : "") +
    (page === "live" ? '<span class="tag">仅观察 · 不下单</span>' : "") +
    btn("refresh", icon("refresh") + " 刷新") +
    (history ? btn("nav:live", icon("live") + " 实时选股", "accent") : "");
}
const stroke = (n) => (n >= 0 ? "#ff6473" : "#26cf9f");
function spark(arr) {
  if (!arr?.length) return "—";
  let prices = arr.map((r) => r[1]),
    min = Math.min(...prices),
    range = Math.max(...prices) - min || 1;
  return `<svg class="spark" viewBox="0 0 90 30"><path d="M0 24H90" stroke="#334053" stroke-dasharray="2 3"/><polyline fill="none" stroke="${stroke(prices.at(-1) - prices[0])}" stroke-width="1.7" points="${arr.map(([t, p]) => [(t / 606) * 89, 27 - ((p - min) / range) * 24].join(",")).join(" ")}"/></svg>`;
}
function gauge(n) {
  return `<svg viewBox="0 0 110 64" class="vis"><path d="M9 55a46 46 0 0 1 92 0" stroke="#2c3849" stroke-width="10" fill="none"/><path d="M9 55a46 46 0 0 1 92 0" pathLength="100" stroke-dasharray="${n} 100" stroke="#ffbf59" stroke-width="10" fill="none"/><path d="M55 55h-34" stroke="#fff1d9" stroke-width="3" transform="rotate(${n * 1.8},55,55)"/><circle cx="55" cy="55" r="5" fill="#ffbf59"/></svg>`;
}
function pillars(n, c) {
  return `<svg class="vis" viewBox="0 0 94 42">${Array.from({ length: 20 }, (_, i) => `<rect x="${i * 4.7}" width="3" y="${35 - 1.6 * i}" height="${6 + 1.6 * i}" rx="1" fill="${i < n * 20 ? c : "#2b394d"}"/>`).join("")}</svg>`;
}
function mood(s, n) {
  if (!s) return "";
  return stats(
    metric(
      "短线情绪",
      `<span class="gold">${num(s.mood, 1)}</span> <span class="muted">/ 100</span>`,
      "昨日涨停群体与市场广度",
      gauge(s.mood),
    ),
    metric(
      "昨日涨停股溢价",
      change(s.premium),
      "开盘中位 " + pct(s.opening_premium, 2, true),
    ),
    metric(
      "主板上涨占比",
      pct(s.breadth),
      num(s.universe, 0) + " 只样本",
      pillars(s.breadth, "#ff6473"),
    ),
    metric(
      "入选观察池",
      n + ' <span class="muted">只</span>',
      "全池竞价有效率 " + pct(s.coverage),
      pillars(s.coverage, "#6ea9ff"),
    ),
  );
}
function chart(a, mode = "auction") {
  if (!a?.length) return empty("无可用曲线");
  let equity = mode === "nav",
    w = 460,
    H = equity ? 146 : 226,
    vals = a.map((r) => r[1]),
    hi = Math.max(...vals),
    lo = Math.min(...vals),
    span = hi - lo || 1,
    vol = Math.max(1, ...a.map((r) => r[2] || 0)),
    Y = (p) => 14 + ((hi - p) / span) * (equity ? 104 : 116),
    X = (r, i) =>
      8 + 392 * (equity ? i / Math.max(a.length - 1, 1) : r[0] / 606),
    points = a.map((r, i) => X(r, i) + "," + Y(r[1])).join(" "),
    base = equity ? 119 : 132;
  return `<div class="chart" data-mode="${mode}"><svg viewBox="0 0 460 ${H}"><defs><linearGradient id="fill${mode}" x2="0" y2="1"><stop stop-color="#ffbb54" stop-opacity=".24"/><stop offset="1" stop-color="#ffbb54" stop-opacity=".01"/></linearGradient></defs>
 ${[0, 0.5, 1].map((v) => `<path d="M8 ${Y(hi - v * span)}H400" stroke="#2b3749" stroke-dasharray="3 3"/><text x="406" y="${Y(hi - v * span) + 4}">${num(hi - v * span, equity ? 0 : 2)}</text>`).join("")}
 <polygon points="8,${base} ${points} 400,${base}" fill="url(#fill${mode})"/>
 <polyline fill="none" stroke="#ffbf59" stroke-width="2.3" points="${points}"/><circle cx="${X(a.at(-1), a.length - 1)}" cy="${Y(vals.at(-1))}" r="3" fill="#ffe5ac"/>
 ${equity ? "" : `<path d="M202 8V202" stroke="#6c7b91" stroke-dasharray="4 4"/>${a.map((r, i) => (r[2] ? `<rect x="${X(r, i) - 3}" y="${199 - (51 * r[2]) / vol}" width="6" height="${(51 * r[2]) / vol}" rx="1" fill="${r[3] == null || r[3] === 0 ? "#58718e" : stroke(r[3])}" opacity=".85"/>` : "")).join("")}`}
 ${(equity ? [date(a[0][0]), date(a[Math.floor(a.length / 2)][0]), date(a.at(-1)[0])] : ["09:15", "09:20", "09:25"]).map((v, i) => `<text x="${8 + i * 194}" y="${H - 4}" text-anchor="${["start", "middle", "end"][i]}">${v}</text>`).join("")}<line class="cross" y1="0" y2="${H - 20}" stroke="#9db1cc" visibility="hidden"/></svg><div class="tip"></div></div>`;
}

function filtered() {
  return rowset
    .filter(
      (x) =>
        (tab === "all" || x[tab]) &&
        (x.ts_code + names[x.ts_code] + (x.theme || ""))
          .toUpperCase()
          .includes(search.trim().toUpperCase()),
    )
    .sort((a, b) =>
      a[sort] == null ? 1 : b[sort] == null ? -1 : (a[sort] - b[sort]) * dir,
    );
}
function list() {
  let rows = filtered(),
    auc = page === "tape",
    live = page === "live";
  if (!rows.some((r) => r.ts_code === selected)) selected = rows[0]?.ts_code;
  let cols = [
    ["rank", "#"],
    ["", "股票 / 题材"],
    ["gain", "涨幅"],
    page === "dragon" && slot === "0940"
      ? ["move", "排名变化"]
      : ["", "竞价走势"],
    [auc ? "rush" : "est_seal", auc ? "尾段抬升" : "封板估计"],
    [
      page === "dragon" ? "est_multi" : "est_promote",
      page === "dragon" ? "三板估计" : "晋级估计",
    ],
    ["", "策略"],
  ];
  $("#list").innerHTML =
    `<table><thead><tr>${cols.map(([k, v], i) => `<th class="${i === 1 ? "l" : ""} ${i === 3 ? "optional" : ""}" ${k ? 'data-sort="' + k + '"' : ""}>${v}${sort === k ? (dir > 0 ? " ↑" : " ↓") : k ? " ↕" : ""}</th>`).join("")}</tr></thead><tbody>${rows
      .map((r) => {
        let c = r.ts_code,
          prob = page === "dragon" ? r.est_multi : r.est_promote;
        return `<tr data-code="${c}" class="${selected === c ? "active" : ""}"><td class="rank ${r.rank <= 3 ? "gold" : ""}">${String(r.rank).padStart(2, "0")}</td><td class="l"><b>${name(c)}</b><small>${code(c)} · ${h((r.theme || "未分类").slice(0, 7))}</small></td><td>${change(r.gain)}</td><td class="optional">${page === "dragon" && slot === "0940" ? (r.move == null ? "新入榜" : '<span class="' + color(r.move) + '">' + (r.move > 0 ? "↑ " : r.move < 0 ? "↓ " : "") + Math.abs(r.move) + "</span>") : spark(ticks[c])}</td><td class="prob">${auc ? change(r.rush) : pct(r.est_seal) + `<div class="line"><div style="width:${100 * r.est_seal}%;background:#ffbf59"></div></div>`}</td><td>${pct(prob)}</td><td>${tag(r.tracks.split(",")[0])}${r.tracks.includes(",") ? '<span class="muted"> +</span>' : ""}</td></tr>`;
      })
      .join("")}</tbody></table>` +
    (rows.length ? "" : empty("未找到符合条件的股票"));
  $("#count").textContent = rows.length + " 只";
  detail();
}
function detail() {
  let r = rowset.find((x) => x.ts_code === selected),
    c = selected,
    el = $("#detail");
  if (!r) {
    el.innerHTML = empty("请选择候选股");
    return;
  }
  let a = ticks[c],
    live = page === "live";
  let chartbox = live
    ? `<div id="book" class="pad">${btn("quote", "刷新五档盘口", "stretch")}</div>`
    : `<div class="plot"><div class="row"><h3>集合竞价</h3><small><span class="gold">━</span> 匹配价　<span class="up">▮</span><span class="down">▮</span> 匹配量</small></div>${chart(a)}${page === "tape" && a?.length ? auctionDetail(a, r) : ""}<small>柱色按未匹配买卖差 · 红买绿卖 · 15 秒采样</small></div>`;
  let risks = r.risks.map(h).join("；");
  el.innerHTML = `<div class="card"><div class="detailtop"><div class="row"><div class="flex"><span class="name">${name(c)}</span>${btn("fav", favs.has(c) ? "★" : "☆", "fav gold")}</div><div><span class="price ${color(r.gain)}">${num(r.px)}</span>${change(r.gain)}</div></div><div class="row"><small>${h(c)} · ${h(r.theme || "未分类")}</small><div>${r.tracks.split(",").map(tag).join("")}</div></div></div>${chartbox}
 <div class="metrics">${[
   ["封板估计", r.est_seal, "gold"],
   ["次日晋级", r.est_promote, "blue"],
   ["炸板风险", r.est_broken, "up"],
 ]
   .map(
     ([k, v, cl]) =>
       `<div><small>${k}</small><b class="${cl}">${pct(v)}</b></div>`,
   )
   .join("")}</div></div>
 <div class="card">${bar("选股逻辑", btn("note", "记复盘笔记", "chip"))}<div class="evidence"><div>${r.selected.length ? "规则首选 · " + r.selected.map(title).join(" / ") : "观察候选 · " + h(r.balanced_reason)}</div><ul>${r.evidence
   .filter((t) => !Object.values(tracks).includes(t))
   .map((t) => "<li>" + h(t) + "</li>")
   .join("")}</ul>
 ${risks ? '<div class="callout warn">风险提醒　' + risks + "</div>" : ""}<div class="callout">今日一课　${h(r.lesson)}</div>
 <div class="metrics"><div><small>一手成交估计</small>${pct(r.est_fill_lot)}</div><div><small>隔夜溢价估计</small>${pct(r.est_premium_next)}</div><div><small>三日收益代理</small>${change(r.est_net)}</div></div>
 <small>观察时点 ${r.minute === 35 ? "09:35" : "09:40"} · 模型训练标签截至 ${date(r.trained_through)}。估计值未经实盘校准，不代表可成交收益。</small></div></div>`;
  if (live) loadBook(c);
}
function board(item) {
  rowset = item.rows || [];
  const s = item.state?.[0];
  body.innerHTML =
    mood(s, rowset.length) +
    `<div class="grid"><div class="card">${bar(page === "tape" ? "竞价异动榜" : page === "dragon" ? "连板潜力榜" : page === "live" ? "盘中观察池" : "短线候选池", `<span class="muted" id="count"></span><input class="search" placeholder="搜索股票 / 代码 / 题材" id="search" value="${h(search)}">`)}
 <div class="filters">${Object.entries(tracks)
   .map(([k, t]) => btn("track:" + k, t, "chip " + (tab === k ? "on" : "")))
   .join(
     "",
   )}</div><div class="tablebox" id="list"></div><div class="foot"># 为综合排名 · 点击表头排序 · ↑ ↓ 切换股票 · + 表示命中多套策略</div></div><div class="right" id="detail"></div></div>`;
  list();
}
async function historyView(token) {
  let data = await get("pulse_day", { dt }),
    item = data[slot];
  if (token !== rev) return;
  const codes = item.rows.map((r) => r.ts_code);
  let plots = await get("tape", { dt, codes });
  if (token !== rev) return;
  dayData = data;
  ticks = plots;
  if (slot === "0940") {
    let prev = new Map(data["0935"].rows.map((o) => [o.ts_code, o.rank]));
    for (let x of item.rows)
      x.move = prev.has(x.ts_code) ? prev.get(x.ts_code) - x.rank : null;
  }
  board(item);
  if (page === "dragon") {
    let top = dayData[slot].rows.filter((x) => x.rank <= 3);
    body.insertAdjacentHTML(
      "afterbegin",
      `<div class="note">按连续三日封板估计排序。当前档综合前三　${top.map((x) => name(x.ts_code)).join("　")}。三板概率与能否成交分别判断。</div>`,
    );
  }
  if (page === "tape")
    body.insertAdjacentHTML(
      "afterbegin",
      `<div class="note">按竞价尾段抬升排序 · 09:24 前末次匹配价至最终撮合。范围为 ${slot === "0935" ? "09:35" : "09:40"} 已入选股票，不能用作 09:25 时点的预测。</div>`,
    );
}
function quotePanel(q) {
  if (!q) return empty("未收到盘口，请刷新");
  let max = Math.max(
    1,
    ...["ask", "bid"].flatMap((k) =>
      [1, 2, 3, 4, 5].map((i) => q[k + i + "_vol"] || 0),
    ),
  );
  return `<div class="row"><b>五档盘口</b><small>${q.fresh ? "最新快照" : "过期 · 仅供查看"}　${h(q.quote_time)}</small></div><div class="book">${["bid", "ask"].map((k, j) => "<div>" + [1, 2, 3, 4, 5].map((i) => `<div class="row" style="--t:${j ? "#12382f" : "#40232d"};--v:${((q[k + i + "_vol"] || 0) / max) * 100}%"><small>${j ? "卖" : "买"}${i}</small><span class="${color(q[k + i] - q.prev_close)}">${num(q[k + i])}</span>${num(q[k + i + "_vol"], 0)}</div>`).join("") + "</div>").join("")}</div><small>腾讯快照 · 手</small>`;
}
async function loadBook(c) {
  let el = $("#book");
  if (!el) return;
  try {
    let q = await api("quotes", { codes: [c] });
    el.innerHTML = quotePanel(q.rows[0]) + btn("quote", "刷新盘口", "chip");
  } catch (e) {
    el.innerHTML = empty(e.message) + btn("quote", "重试");
  }
}
const today = () =>
  new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Shanghai" })
    .format(new Date())
    .replaceAll("-", "");
async function live(token) {
  let day = today(),
    a = await api("pulse_forward", { dt: day });
  if (token !== rev) return;
  liveRows = a;
  ticks = {};
  let cur = a.find((x) => x.stamp === captureSlot) || a.at(-1);
  if (cur) board(cur);
  else
    body.innerHTML = panel(
      "盘中观察池",
      empty(
        "今天还没有留档。交易日 09:35 和 09:40 可采集，其他时间可查看自选五档或历史回放。",
      ) +
        '<div class="pad flex">' +
        btn("nav:watch", "自选五档") +
        btn("nav:home", "历史回放") +
        "</div>",
    );
  body.insertAdjacentHTML(
    "afterbegin",
    `<div class="card" style="margin-bottom:16px">${bar(date(day) + " · 上海时间", `<span id="clock"></span>${a.length ? '<select id="snap">' + a.map((x) => option(x.stamp, x.stamp.slice(0, 6), cur.stamp)).join("") + "</select>" : ""}${health.cloud ? "云端同步" : btn("prepare", "盘前准备") + btn("auto", auto ? "停止自动采集" : "自动采集", auto ? "gold" : "") + btn("capture", "立即采集", "accent")}`)}<div class="foot">${cur ? "快照来源 " + h(cur.state[0].auction_source) + " · " + num(cur.state[0].compute_ms, 0) + " ms · " : ""}${health.cloud ? (cur && !cur.complete ? "观察快照，风险或竞价数据未核全，暂停买入提醒。" : "读取手机同源快照，点击刷新更新。") : "自动采集仅在客户端打开时运行。竞价原始录盘需提前运行盘前程序。不会提交委托。"}</div></div>`,
  );
}
async function watch(token) {
  let ids = [...favs],
    q = ids.length ? (await api("quotes", { codes: ids })).rows : [];
  if (token !== rev) return;
  body.innerHTML = panel(
    "自选行情 · " + ids.length + " / 60",
    table(
      ["股票", "最新价", "涨跌幅", "买一", "卖一", "成交额", "时效", ""],
      ids
        .map((c) => {
          let x = q.find((o) => o.ts_code === c) || {};
          return `<tr><td><b>${name(c)}</b><small>${c}</small></td><td>${num(x.price)}</td><td>${change(x.pct == null ? null : x.pct / 100)}</td><td>${num(x.bid1)}</td><td>${num(x.ask1)}</td><td>${money(x.amount_yuan)}</td><td>${x.fresh ? "最新" : "过期或缺失"}<small>${h(x.quote_time)}</small></td><td>${btn("depth:" + c, "五档", "chip")} ${btn("remove:" + c, "移除", "ghost")}</td></tr>`;
        })
        .join(""),
    ),
    (shared?'<a class="chip" href="/#positions">云端持仓手记</a>':"")+ `<input class="search" id="addcode" placeholder="沪深主板六位代码">${btn("add", "添加自选", "accent")}`,
  );
}

let analysisRows = [],
  navSeries = [],
  trades = [],
  cases = [],
  labSort = "ret",
  labDir = -1,
  orderSide = "all",
  legacy = false;
const pick = (id, pairs, k) =>
  `<select id="${id}">${pairs.map(([v, l]) => option(v, l, k)).join("")}</select>`;
const scenarios = () =>
  tabs(
    "family",
    { pulse: "短线引擎", legacy: "经典策略" },
    legacy ? "legacy" : "pulse",
  ) + tabs("scenario", { normal: "常规", stress: "压力" }, condition);
async function models() {
  let z = legacy
    ? { results: await get("research") }
    : await get("pulse_report");
  report = z;
  analysisRows = z.results.filter((x) => x.condition === condition);
}
async function lab(token) {
  await models();
  if (token !== rev) return;
  let rows = analysisRows
      .slice()
      .sort((a, b) => (a[labSort] - b[labSort]) * labDir),
    best = rows[0];
  body.innerHTML =
    stats(
      metric("对比策略", rows.length, "共享现金 · 初始 5 万元"),
      metric(
        "最高累计收益",
        change(Math.max(...rows.map((x) => x.ret))),
        "2025.07.01 — 2026.12.25",
      ),
      metric(
        "最小最大回撤",
        change(Math.max(...rows.map((x) => x.dd))),
        "回撤取历史峰值至谷底",
      ),
      metric(
        "最高平均仓位",
        pct(Math.max(...rows.map((x) => x.exposure))),
        "日终股票市值占比",
      ),
    ) +
    panel(
      "策略横向对照",
      `<div class="foot">${legacy ? "经典账户未计算三板捕获。" : "捕获计首板收盘已持有、之后连续三板的行情。全市场共 929 次。"} 点击策略查看成交和退出。压力场景提高滑点、延迟一分钟并压低参与率。</div><div class="tablebox"><table><thead><tr><th>策略</th>${Object.entries(
        {
          ret: "累计收益",
          dd: "最大回撤",
          n: "交易",
          win: "胜率",
          exposure: "资金利用率",
          captured: "捕获",
          h1: "25 下半年",
          h2: "26 上半年",
          h3: "26 下半年",
        },
      )
        .map(
          ([k, v]) =>
            `<th data-act="labsort:${k}">${v}${k === labSort ? (labDir < 0 ? " ↓" : " ↑") : ""}</th>`,
        )
        .join(
          "",
        )}</tr></thead><tbody>${rows.map((x) => `<tr data-detail="${x.strategy}"><td><b>${title(x.strategy)}</b><small>${h(x.strategy)}</small></td><td>${change(x.ret)}</td><td>${change(x.dd)}</td><td>${x.n}</td><td>${pct(x.win)}</td><td>${pct(x.exposure)}</td><td>${x.captured ?? "—"}</td><td>${change(x.h1)}</td><td>${change(x.h2)}</td><td>${change(x.h3)}</td></tr>`).join("")}</tbody></table></div>`,
      scenarios(),
    ) +
    '<div class="note">同一历史区间反复比较可能导致过拟合。最佳历史值不代表未来收益，独立分支和组合账户不能直接相加。</div>';
}
const status = {
  buy: "买入成交",
  sell: "卖出成交",
  partial_buy: "部分买入",
  partial_sell: "部分卖出",
  unfilled: "未成交",
  risk: "风控拦截",
  cash_or_lot: "资金不足一手",
  sealed_935: "已封板",
  held_or_full: "已持有或满仓",
  defer: "延后退出",
  missing_reference: "缺参考行情",
  missing_day: "缺日行情",
};
function fills(detail) {
  try {
    let rows =
      typeof detail === "string"
        ? JSON.parse(detail.replaceAll("(", "[").replaceAll(")", "]"))
        : detail;
    if (Array.isArray(rows))
      return (
        rows
          .map(
            ([m, q, price]) =>
              `${String(9 + Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}　${num(q, 0)} 股 × ${num(price)} 元`,
          )
          .join("<br>") || "—"
      );
  } catch {}
  return h(detail || "—");
}
function orderTable() {
  let x = trades.filter(
    (t) =>
      (!logDay || t.day === logDay) &&
      (orderSide === "all" ||
        t.side === orderSide ||
        (orderSide === "filled" && t.qty > 0)),
  );

  $("#orders").innerHTML = table(
    [
      "交易日",
      "股票",
      "方向",
      "首试时点",
      "结果",
      "成交股数",
      "成交金额",
      "费用",
      "实现盈亏",
      "成交明细",
    ],
    x
      .slice()
      .reverse()
      .map(
        (t) =>
          `<tr><td>${date(t.day)}</td><td>${name(t.code)}<small>${t.code}</small></td><td class="${t.side === "buy" ? "up" : "down"}">${t.side === "buy" ? "买" : "卖"}</td><td>${t.first == null ? "—" : (t.first >= 60 ? "10" : "09") + ":" + String(t.first % 60).padStart(2, "0")}</td><td>${status[t.status] || h(t.status)}</td><td>${num(t.qty, 0)}</td><td>${num(t.amount)}</td><td>${num(t.fee)}</td><td class="${color(t.pnl)}">${num(t.pnl)}</td><td>${btn("trade:" + trades.indexOf(t), "查看", "chip")}</td></tr>`,
      )
      .join(""),
  );
}
async function timing(token) {
  await models();
  if (token !== rev) return;
  if (!analysisRows.some((x) => x.strategy === account))
    account = analysisRows[0].strategy;
  let data = await get(legacy ? "replay" : "pulse_replay", {
    strategy: account,
    condition,
  });
  if (token !== rev) return;
  let { nav, summary: r, orders } = data;
  trades = orders;
  navSeries = nav.map((n) => [n.day, n.equity]);
  let tests = report.results.filter(
    (x) =>
      x.strategy === account && !["normal", "stress"].includes(x.condition),
  );
  body.innerHTML =
    `<div class="actions" style="margin-bottom:15px">${scenarios()}${pick(
      "account",
      analysisRows.map((x) => [x.strategy, title(x.strategy)]),
      account,
    )}<div class="spacer"></div>${btn("export", "导出委托 CSV")}</div>` +
    stats(
      metric("期末权益 · 元", num(nav.at(-1).equity), "初始资金 50,000"),
      metric("累计收益", change(r.ret), "平均仓位 " + pct(r.exposure)),
      metric("最大回撤", change(r.dd), "仍持有 " + r.open_end + " 笔"),
      metric("交易胜率", pct(r.win), r.n + " 笔 · 总费用 " + num(r.fees)),
    ) +
    `<div class="grid">${panel("账户权益曲线", '<div class="pad">' + chart(navSeries, "nav") + "</div>", "<small>日终权益 · 元</small>")}
 ${panel("买卖时机复盘", `<div class="pad stack"><p>${account === "baseline" ? "原附加仓满 3 天退出。" : legacy ? "经典账户请按委托时点和成交记录复核。" : "附加仓原上限 3 天，前日仍封在二板及以上时可延至第 5 天。"} 先看信号，再查下一分钟起是否符合成交条件。</p><div class="callout">${r.captured != null ? "首板收盘捕获 " + r.captured + " / " + r.universe + "　·　新增买入 " + r.pulse_buys + " 笔" : "本组未计算捕获率"}<br>缺行情估值记录 ${r.stale}　·　历史模拟</div>${tests.length ? btn("robust", "参数扰动与剔除大赢家", "stretch") : ""}</div>`)}</div><div style="margin-top:16px">${panel("买卖委托记录", '<div id="orders"></div>', pick("logdate", [["", "全部日期"], ...[...new Set(trades.map((t) => t.day))].reverse().map((d) => [d, date(d)])], logDay) + tabs("side", { all: "全部", filled: "成交", buy: "买入", sell: "卖出" }, orderSide))}</div>`;
  orderTable();
}
function popup(t, s) {
  modal.innerHTML =
    bar(t, btn("close", "关闭 ×", "ghost")) +
    '<div class="pad">' +
    s +
    "</div>";
  if (!modal.open) modal.showModal();
}
function trade(i) {
  let t = trades[i],
    chain = trades.filter((o) => o.code === t.code && o.entry === t.entry);
  popup(
    name(t.code) + " · " + h(t.code),
    (t.reason ? '<div class="callout">入选依据　'+h(t.reason)+'</div>' : "") +
    '<div id="candles"></div><p>计划首试时间可能早于实际成交。明细按成交时间、股数和价格展示。</p>' +
      table(
        ["日期", "方向", "状态", "逐分钟成交", "盈亏"],
        chain
          .map(
            (o) =>
              `<tr><td>${date(o.day)}</td><td>${o.side === "buy" ? "买入" : "卖出"}</td><td>${status[o.status] || h(o.status)}</td><td>${fills(o.detail)}</td><td>${num(o.pnl)}</td></tr>`,
          )
          .join(""),
      ) +
      '<div class="callout">复盘问题：入场后是否封板？若次日开盘走弱，持有到第 3 天是否改善了结果？检查实际卖出窗口和成交费用。</div>' +
      btn("jump:" + t.entry + "," + t.code, "查看入场日候选"),
  );
  const box = $("#candles");
  get("candles", { code: t.code, dt: t.entry, end: chain.at(-1).day })
    .then((rows) => (box.innerHTML = candles(rows, chain)))
    .catch((e) => (box.innerText = e.message));
}
function robust() {
  let z = report.results.filter((x) => x.strategy === account);
  popup(
    title(account) + " · 鲁棒性测试",
    table(
      ["情形", "收益", "回撤", "仓位", "捕获"],
      z
        .map(
          (x) =>
            `<tr><td>${h(x.condition)}</td><td>${change(x.ret)}</td><td>${change(x.dd)}</td><td>${pct(x.exposure)}</td><td>${x.captured}</td></tr>`,
        )
        .join(""),
    ) +
      `<div class="callout">cap 为续持天数，weight 为新增仓位百分比，omit5 为剔除最大五笔盈利，delay2 为延迟两分钟。相对原基准的分块重采样 5% 至 95% 分位为 ${pct(z[0].relative_p05)} 至 ${pct(z[0].relative_p95)}。baseline 的扰动使用续持框架。</div>`,
  );
}
const courses = {
  ice: [
    "冰点之后，谁在修复？",
    "对照昨日全市场中位涨幅和昨日涨停群体在早盘的表现。个股逆势高开还需要板块跟随和成交支持。",
  ],
  crowd: [
    "逆势强，还是跌得少？",
    "把个股绝对涨幅和相对强度分开，再看成交是否集中。大盘普跌时，相对强度很容易被放大。",
  ],
  relay: [
    "从封板到晋级有多远？",
    "封板、次日晋级、第三板是三个条件。先排除已经买不进去的股票，再对照次日表现。",
  ],
  returning: [
    "二波启动还是短暂反抽？",
    "检查前期涨停记录、调整深度和开盘后承接。对照昨日题材同伴，看个股是否率先走强。",
  ],
};
async function learn(token) {
  let data = await get("pulse_cases", { dt, strategy: lesson });
  if (token !== rev) return;
  cases = data;
  body.innerHTML = `<div class="actions" style="margin-bottom:15px">${tabs("course", Object.fromEntries(Object.entries(tracks).slice(1)), lesson)}${btn("notes", "我的复盘笔记", "chip")}</div>
 <div class="grid"><div>${panel("历史训练集 · 先判断再揭晓", table(["日期", "当日榜首", "观察涨幅", "竞价抬升", "预测收益代理", "练习"], data.map((r, i) => `<tr data-case="${i}"><td>${date(r.dt)}</td><td>${name(r.ts_code)}<small>${r.ts_code}</small></td><td>${change(r.gain)}</td><td>${change(r.rush)}</td><td>${change(r.est_net)}</td><td class="gold">开始 →</td></tr>`).join("")), "<small>09:35 · 仅含所选日期以前已成熟样本</small>")}</div>
 <div>${panel(courses[lesson][0], `<div class="pad stack"><p>${courses[lesson][1]}</p><div class="callout">练习时先记录你看好的条件和放弃的理由，再揭晓当天及后续表现。重点对比判断依据，不只看盈亏。</div></div>`)}
 ${panel("怎样读懂预测", `<div class="pad stack"><p>封板估计看当日收盘是否涨停。晋级估计要求今天和下一个交易日都涨停。</p><p>三日收益代理用第三个交易日开盘价与观察价比较，扣 0.4 个百分点，并在 −20% 到 25% 截尾。不能代替成交回测。</p><p>竞价尾段抬升从 09:24 前最后一笔有效匹配价算到最终撮合价。缺数据时显示横线。</p></div>`)}</div></div>`;
}
function practice(i, show = false) {
  let r = cases[i],
    key = "memo:" + r.dt + ":" + r.ts_code;
  popup(
    tracks[lesson] + " · " + name(r.ts_code) + " " + date(r.dt),
    `<div class="stack"><p>早盘涨幅 ${change(r.gain)}　尾段抬升 ${change(r.rush)}　模型三日收益代理 ${change(r.est_net)}</p>${show ? `<div class="callout">当日连板高度 ${r.board}　次日高度 ${r.next_board}　实际三日收益代理 ${change(r.net)}。这是历史结果，不能据此认定可成交。</div>` : "<p>" + courses[lesson][1] + "</p>"}<textarea id="journal" placeholder="哪些信号支持你的判断？出现什么情况会放弃？">${h(note(key) || "")}</textarea><div class="actions">${btn("save:" + key, "保存笔记", "accent")}${show ? btn("jump:" + r.dt + "," + r.ts_code, "回到当日观察池") : btn("reveal:" + i, "揭晓结果")}</div></div>`,
  );
}

async function dataPage(token) {
  let [cat, z] = await Promise.all([get("catalog"), get("pulse_report")]);
  if (token !== rev) return;
  let raw = z.auction.reduce((n, x) => n + x.comparable, 0),
    roles = {
      unassigned: "暂未分配",
      risk: "风险事件",
      context: "个股资料",
      experimental: "实验因子",
      multisource: "多源评分",
      snapshot: "扫描输入",
      breadth: "市场广度",
      market_context: "市场环境",
      replay: "模拟回放",
    };
  body.innerHTML =
    stats(
      metric(
        "数据集",
        cat.length,
        "有文件 " + cat.filter((x) => x.available).length,
      ),
      metric(
        "日线末日",
        date(health.latest.daily),
        "交易日历至 " + date(health.latest.calendar),
      ),
      metric("竞价核对", num(raw, 0), "按股票交易日"),
      metric("缺失市场日", z.missing.length, "未填充缺失数据"),
    ) +
    `<div class="grid"><div>${panel("数据清单", table(["数据表", "用途", "原始分片", "清洗文件", "状态"], cat.map((x) => `<tr><td>${h(x.table)}</td><td>${roles[x.role] || h(x.role)}</td><td>${x.parts}</td><td>${x.clean ? "有" : "—"}</td><td>${x.available ? (x.check_clean_age ? "检查时效" : '<span class="down">有文件</span>') : "缺失"}</td></tr>`).join("")))}</div><div>${panel(
      "接入状态",
      '<div class="pad stack">' +
        Object.entries(health.latest)
          .map(
            ([k, v]) =>
              `<div class="row"><span>${h(k)}</span><span class="muted">${h(v)}</span></div>`,
          )
          .join("") +
        "</div>",
    )}
 ${panel("竞价质量", '<div class="pad stack">' + z.auction.map((x) => `<p>${x.exchange}　可核对 ${num(x.comparable, 0)}　不一致 ${x.mismatch}</p>`).join("") + "<p>缺失 " + z.missing.map((x) => date(x.dt) + " " + h(x.exchange)).join("、") + "</p></div>")}</div></div>`;
}
async function extra(token) {
  let x = await get("session", { dt });
  if (token !== rev) return;
  let s = x.context;
  let html =
    panel(
      "市场背景 · 前一交易日 " + date(s.prev),
      `<div class="pad book"><div>领先题材　${h(s.leading_theme)}<br>最高板　${h(s.max_streak)}</div><div>板块上涨中位数　${pct(s.breadth_median)}<br>资金净流入比　${num(s.market_flow_rate)}%</div></div>`,
    ) +
    panel(
      "经典早盘候选",
      table(
        ["股票", "行业", "涨幅", "综合分", "竞价失衡", "风险提示"],
        x.morning
          .map(
            (r) =>
              `<tr><td>${name(r.ts_code)}</td><td>${h(r.sector)}</td><td>${change(r.gain)}</td><td>${num(r.composite, 3)}</td><td>${pct(r.auc_imb_925)}</td><td>${h(r.risk_notes || "未触发")}</td></tr>`,
          )
          .join(""),
      ),
    ) +
    panel(
      "经典三赛道 · 09:40 观察",
      table(
        ["赛道", "排名", "股票", "涨幅", "风险提示"],
        x.watch
          .map(
            (r) =>
              `<tr><td>${h(r.track)}</td><td>${r.rk}</td><td>${name(r.ts_code)}</td><td>${change(r.gain40)}</td><td>${h(r.risk_notes || "未触发")}</td></tr>`,
          )
          .join(""),
      ),
    );
  popup("经典引擎对照 · " + date(dt), html);
}
async function archive() {
  let day = $("#archiveDate").value.replaceAll("-", "");
  let [items, marks, oldRows, oldMarks] = await Promise.all(
    ["pulse_forward", "pulse_marks", "forward", "marks"].map((k) =>
      api(k, { dt: day }),
    ),
  );
  let html = items
    .map((x) =>
      panel(
        "短线观察 " + x.stamp.slice(0, 6),
        table(
          ["股票", "观察价", "涨幅", "评分"],
          x.rows
            .map(
              (r) =>
                `<tr><td>${name(r.ts_code)}</td><td>${num(r.px)}</td><td>${change(r.gain)}</td><td>${num(r.score, 4)}</td></tr>`,
            )
            .join(""),
        ),
      ),
    )
    .join("");
  for (let [k, v] of Object.entries({ ...marks, 经典引擎: oldMarks })) {
    html += panel(
      k + " · 观察后收益",
      table(
        ["股票", "排名", "T+1", "T+3", "T+5"],
        v.rows
          .map(
            (r) =>
              `<tr><td>${name(r.ts_code)}</td><td>${r.rank}</td><td>${change(r.close_return_1)}</td><td>${change(r.close_return_3)}</td><td>${change(r.close_return_5)}</td></tr>`,
          )
          .join(""),
      ),
    );
  }
  popup(
    "盘中留档 · " + date(day),
    '<div class="note">经典引擎 ' +
      oldRows.length +
      " 次快照。以后续复权收盘价计算，未模拟成交。</div>" +
      html,
  );
}
function exportOrders() {
  let cols = Object.keys(trades[0] || {}),
    text = [cols, ...trades.map((t) => cols.map((k) => t[k] ?? ""))]
      .map((row) =>
        row.map((x) => '"' + String(x).replaceAll('"', '""') + '"').join(","),
      )
      .join("\r\n");
  let url = URL.createObjectURL(
      new Blob(["\ufeff", text], { type: "text/csv;charset=utf-8" }),
    ),
    a = document.createElement("a");
  a.href = url;
  a.download = account + "-" + condition + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
async function render() {
  let token = ++rev;
  chrome();
  body.innerHTML = empty("正在读取数据…");
  try {
    if (["home", "dragon", "tape"].includes(page)) {
      await historyView(token);
      if (token !== rev) return;
      tools.insertAdjacentHTML("afterbegin", btn("extra", "经典对照", "chip"));
    } else
      await { live, watch, lab, timing, learn, data: dataPage }[page](token);
    if (shared && token === rev && page==="data")
        body.insertAdjacentHTML("afterbegin",'<div class="callout">这里是 PC 历史研究数据目录。实时更新与竞价覆盖请查看实时榜。</div>');
      if (page === "live" && token === rev)
      body.insertAdjacentHTML(
        "beforeend",
        `<div class="card" style="margin-top:16px">${bar("前向观察", `<input id="archiveDate" type="date" value="${date(today())}">${btn("archive", "查看留档与 T+1 / 3 / 5") + (shared?"":btn("classic", "经典引擎采集"))}`)}</div>`,
      );
  } catch (e) {
    if (token === rev)
      body.innerHTML =
        empty("读取失败 · " + e.message) + btn("refresh", "重新加载");
  }
}
function reset() {
  tab = "all";
  search = "";
  selected = "";
  sort = page === "dragon" ? "est_multi" : page === "tape" ? "rush" : "rank";
  dir = sort === "rank" ? 1 : -1;
}
function go(k) {
  page = k;
  reset();
  window.scrollTo(0, 0);
  return render();
}
async function setFav(c) {
  if(shared)return syncProfile({key:"favs",code:c,add:!favs.has(c)});
  if (favs.has(c)) favs.delete(c);
  else if (favs.size < 60) favs.add(c);
  else return toast("最多 60 只");
  localStorage.setItem("favs", JSON.stringify([...favs]));
}
function select(c) {
  selected = c;
  document.querySelectorAll("#list tr[data-code]").forEach((r) => {
    r.classList.toggle("active", r.dataset.code === c);
    if (r.dataset.code === c) r.scrollIntoView({ block: "nearest" });
  });
  detail();
}
async function action(k, v) {
  switch (k) {
    case "nav":
      await syncProfile();
      return go(v);
    case "refresh":
      cache = {};
      return boot();
    case "previous":
    case "next":
      dt =
        calendar[
          Math.min(
            calendar.length - 1,
            Math.max(0, calendar.indexOf(dt) + (k === "next" ? 1 : -1)),
          )
        ];
      reset();
      break;
    case "slot":
      slot = v;
      break;
    case "track":
      tab = v;
      document
        .querySelectorAll(".filters button")
        .forEach((b) =>
          b.classList.toggle("on", b.dataset.act === "track:" + v),
        );
      $("#list").scrollTop = 0;
      return list();
    case "fav":
      await setFav(selected);
      return detail();
    case "remove":
      await setFav(v);
      break;
    case "add": {
      let code = $("#addcode").value.trim();
      if (!/^(60|00)[0-9]{4}$/.test(code))
        return toast("请输入 60 或 00 开头的六位主板代码");
      let c = code + (code.startsWith("60") ? ".SH" : ".SZ");
      if (!names[c]) return toast("证券基础表中没有该代码");
      if (!favs.has(c)) await setFav(c);
      break;
    }
    case "quote":
      return loadBook(selected);
    case "depth": {
      let q = await api("quotes", { codes: [v] });
      return popup(name(v), quotePanel(q.rows[0]));
    }
    case "auto":
      auto = !auto;
      break;
    case "capture":
    case "classic":
    case "prepare": {
      let p = k === "prepare",
        result = await api(
          p ? "pulse_prepare" : k === "classic" ? "capture" : "pulse_capture",
          p ? { dt: today() } : {},
        );
      toast(
        p
          ? "准备完成，共 " + result.count + " 只"
          : k === "classic"
            ? "经典留档完成"
            : "观察快照已保存",
      );
      captureSlot = "";
      if (page !== "live") return;
      break;
    }
    case "scenario":
      condition = v;
      logDay = "";
      break;
    case "family":
      legacy = v === "legacy";
      account = legacy ? "filtered" : "hold";
      labSort = "ret";
      logDay = "";
      break;
    case "labsort":
      labDir = labSort === v ? -labDir : -1;
      labSort = v;
      break;
    case "side":
      orderSide = v;
      break;
    case "trade":
      return trade(Number(v));
    case "export":
      return exportOrders();
    case "robust":
      return robust();
    case "close":
      return modal.close();
    case "jump": {
      modal.close();
      page = "home";
      reset();
      [dt, selected] = v.split(",");
      slot = "0935";
      let wanted = selected;
      await render();
      if (wanted !== selected)
        toast("该股票未进当日 09:35 短线候选，已展示全榜");
      else select(wanted);
      return;
    }
    case "course":
      lesson = v;
      break;
    case "reveal":
      await saveNote(
        "memo:" + cases[v].dt + ":" + cases[v].ts_code,
        $("#journal").value,
      );
      modal.close();
      return practice(Number(v), true);
    case "note": {
      let key = "memo:" + (page === "live" ? today() : dt) + ":" + selected;
      return popup(
        name(selected) + " · 复盘笔记",
        `<textarea id="journal" placeholder="入选原因、风险、退出条件与验证结果">${h(note(key) || "")}</textarea>${btn("save:" + key, shared?"保存至云端":"保存到本机", "accent")}`,
      );
    }
    case "save":
      await saveNote(v, $("#journal").value);
      modal.close();
      return toast(shared?"已保存至云端":"已保存至本机");
    case "notes":
      await syncProfile();
      return popup(
        "我的复盘笔记",
        Object.keys(shared?profile:localStorage)
          .filter((k) => k.startsWith("memo:") && note(k))
          .sort()
          .reverse()
          .map((k) => {
            let [, d, c] = k.split(":");
            return panel(
              date(d) + " · " + name(c),
              '<div class="pad" style="white-space:pre-wrap">' +
                h(note(k)) +
                "</div>",
              btn("delete:" + k, "删除", "ghost"),
            );
          })
          .join("") || empty("尚未保存笔记"),
      );
    case "delete":
      if (confirm("确定删除本条笔记？")) await saveNote(v,null);
      return action("notes");
    case "archive":
      return archive();
    case "extra":
      return extra(rev);
  }
  return render();
}
document.addEventListener("click", async (e) => {
  let el = e.target.closest(
    "[data-act],[data-code],[data-sort],[data-detail],[data-case]",
  );
  if (!el) return;
  let ds = el.dataset;
  try {
    if (ds.act) {
      let [k, ...rest] = ds.act.split(":");
      if (el.tagName === "BUTTON") el.disabled = true;
      await action(k, rest.join(":"));
    }
    if (ds.code) select(ds.code);
    if (ds.sort) {
      dir = sort === ds.sort ? -dir : ds.sort === "rank" ? 1 : -1;
      sort = ds.sort;
      list();
    }
    if (ds.detail) {
      account = ds.detail;
      logDay = "";
      go("timing");
    }
    if (ds.case) practice(Number(ds.case));
  } catch (err) {
    toast(err.message);
  } finally {
    if (el.tagName === "BUTTON") el.disabled = false;
  }
});
document.addEventListener("input", (e) => {
  if (e.target.id === "search") {
    search = e.target.value;
    list();
  }
});
document.addEventListener("change", (e) => {
  let { id, value } = e.target;
  if (id === "dates") {
    dt = value;
    reset();
  } else if (id === "snap") captureSlot = value;
  else if (id === "account") {
    account = value;
    logDay = "";
  } else if (id === "logdate") {
    logDay = value;
    return orderTable();
  } else return;
  render();
});
document.addEventListener("keydown", (e) => {
  if (
    modal.open ||
    /INPUT|TEXTAREA|SELECT/.test(e.target.tagName) ||
    !$("#list")
  )
    return;
  if (["ArrowUp", "ArrowDown"].includes(e.key)) {
    e.preventDefault();
    let rows = filtered(),
      x =
        rows[
          rows.findIndex((r) => r.ts_code === selected) +
            (e.key === "ArrowUp" ? -1 : 1)
        ];
    if (x) select(x.ts_code);
  }
});
document.addEventListener("pointermove", (e) => {
  let el = e.target.closest(".chart");
  if (!el) {
    document
      .querySelectorAll(".tip")
      .forEach((t) => (t.style.display = "none"));
    document
      .querySelectorAll(".cross")
      .forEach((l) => l.setAttribute("visibility", "hidden"));
    return;
  }
  let svg = el.querySelector("svg"),
    p = new DOMPoint(e.clientX, e.clientY).matrixTransform(
      svg.getScreenCTM().inverse(),
    ),
    isNav = el.dataset.mode === "nav",
    a = isNav ? navSeries : ticks[selected],
    fraction = Math.max(0, Math.min(1, (p.x - 8) / 392));
  let i = isNav
      ? Math.round((a.length - 1) * fraction)
      : a.reduce(
          (b, x, j) =>
            Math.abs(x[0] - fraction * 606) < Math.abs(a[b][0] - fraction * 606)
              ? j
              : b,
          0,
        ),
    r = a[i],
    t = el.querySelector(".tip"),
    l = el.querySelector(".cross");
  l.setAttribute("visibility", "visible");
  l.setAttribute("x1", p.x);
  l.setAttribute("x2", p.x);
  t.innerHTML = isNav
    ? date(r[0]) + "<br>权益 " + num(r[1])
    : "09:" +
      String(15 + Math.floor(r[0] / 60)).padStart(2, "0") +
      ":" +
      String(r[0] % 60).padStart(2, "0") +
      "<br>价格 " +
      num(r[1]) +
      "<br>匹配量 " +
      num(r[2], 0) +
      "<br>未匹配差 " +
      num(r[3], 0);
  t.style.display = "block";
  t.style.left = fraction > 0.5 ? "5%" : "52%";
});
setInterval(() => {
  let stamp = new Date().toLocaleTimeString("en-GB", {
    timeZone: "Asia/Shanghai",
  });
  if ($("#clock")) $("#clock").textContent = stamp;
  let key = today() + stamp.slice(0, 5);
  if (
    auto &&
    ["09:35", "09:40"].includes(stamp.slice(0, 5)) &&
    stamp.slice(-2) >= "03" &&
    attempt !== key
  ) {
    attempt = key;
    action("capture").catch((e) => toast(e.message));
  }
}, 1000);
async function boot() {
  try {
    await syncProfile();
    [health, names, calendar] = await Promise.all([
      api("health"),
      api("directory"),
      api("calendar").then((r) => r.history),
    ]);
    dt = dt || calendar.at(-1);
    $("#status").textContent =
      shared?"统一云端 · 历史研究":health.session === "open_day" ? "本地引擎 · 交易日" : "本地引擎 · 休市";
    await render();
  } catch (e) {
    body.innerHTML =
      empty("无法读取引擎 · " + e.message) + btn("refresh", "重试");
  }
}
boot();
function auctionDetail(a, r) {
  const valid = a.filter((v) => v[0] < 600 && v[2] != null),
    last = valid.at(-1),
    prior = valid.filter((v) => v[0] < 540).at(-1);
  return `<div class="metrics"><div><small>尾段抬升</small>${change(r.rush)}</div><div><small>末笔匹配量</small>${money(last?.[2])}</div><div><small>末段增量</small>${prior?.[2] ? change(last[2] / prior[2] - 1) : "—"}</div></div><small>${r.quality ? "竞价数据通过覆盖与开盘价检查" : "竞价路径不完整，谨慎解读"} · 末笔截至撮合前</small>`;
}
function candles(rows, chain) {
  if (!rows.length) return empty("缺少日线数据");
  const hi = Math.max(...rows.map((x) => x.high)),
    lo = Math.min(...rows.map((x) => x.low)),
    width = 800 / rows.length;
  const y = (x) => 30 + (126 * (hi - x)) / (hi - lo || 1);
  let marks = rows
    .map((r, i) => {
      let x = 7 + width * (i + 0.5),
        t = chain.find((v) => v.day === r.trade_date && v.qty > 0),
        fill = stroke(r.close - r.open);
      return `<g><title>${date(r.trade_date)} 开 ${r.open} 高 ${r.high} 低 ${r.low} 收 ${r.close}</title><path stroke="${fill}" d="M${x} ${y(r.high)}V${y(r.low)}"/><rect fill="${fill}" x="${x - width * 0.3}" width="${width * 0.6}" y="${y(Math.max(r.open, r.close))}" height="${Math.max(1, Math.abs(y(r.open) - y(r.close)))}"/>${t ? `<text text-anchor="middle" fill="${t.side === "buy" ? "#ffbf59" : "#72a9ff"}" x="${x}" y="${y(r.high) - 10}">${t.side === "buy" ? "买" : "卖"}</text>` : ""}</g>`;
    })
    .join("");
  return `<div class="row"><h3>模拟成交日 · 未复权日线</h3><small>${date(rows[0].trade_date)} — ${date(rows.at(-1).trade_date)}　悬停查看开高低收</small></div><svg viewBox="0 0 880 185" width="100%">${[hi, (hi + lo) / 2, lo].map((v) => `<path d="M5 ${y(v)}H804" stroke="#2b3749"/><text x="818" y="${y(v) + 5}" fill="#96a6c0">${num(v)}</text>`).join("")}${marks}</svg>`;
}
