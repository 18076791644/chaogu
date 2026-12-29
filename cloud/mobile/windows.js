// Loaded before app.js; all reads use the authenticated account snapshot.
function windowToday() {
  const phaseNames = {auction:"集合竞价",morning:"早盘观察",wrap:"委托核对",quiet:"日间静默",late:"尾盘观察",closing:"收盘竞价",closed:"休市时段"};
  const p=state.window_phase, view=state.window_view, health=state.window_health;
  const age=(Date.parse(state.at)-Date.parse(view?.at))/1000;
  const fresh=health?.ok && view?.date===state.date && age>=0 && age<90 &&
    ["morning","late","wrap"].includes(p);
  const stamp=view?.at?.slice(11,19);
  const msg=health?.ok===false ? "行情校验未通过，保留上次记录" :
    p==="quiet" ? "后台持续记录，14:30 再看尾盘" :
    p==="wrap" ? "核对未成委托，留意券商实际状态" :
    fresh ? "观察数据已更新" : "等待窗口内的新鲜报价";
  const n=state["0925"], late=p==="late" || state.at.slice(11,16)>="14:30";
  return '<div class="session"><small>'+h(state.date)+'　/　沪深主板</small>'+
    '<h1>'+h(phaseNames[p] || "等待同步")+'</h1>'+
    '<div class="clocks"><span class="'+(!late?'focus':'')+'">早盘　09:30 – 10:10</span><span class="'+(late?'focus':'')+'">尾盘　14:30 – 14:57</span></div>'+
    '<p>'+h(msg)+'</p></div>'+
    (state.lots?.rows.length?card(line("持仓手记",btn("page:3","查看批次"))+lotSummary()):"")+
    card(line("交易计划",'<small class="gold">仅观察</small>')+
      '<p>双窗模型历史测试未通过，未生成买卖计划。自设提醒独立运行。</p>'+
      '<small>'+h(!state.window_training ? "同源训练 · 等待完整交易日" : !state.window_training.ok ? "训练资料不齐 · 暂停更新" : state.window_training.shadow ? "已训练 · 仅后台验证" : "同源标签成熟 "+state.window_training.mature+" / 60 日 · 未启用")+'</small>'+
      '<div class="metrics">'+metric("竞价合格轮数",state.auction?.date===state.date?Object.values(state.auction.rounds||{}).filter(x=>x.ok).length+" / 58":"—")+
      metric("竞价入榜",n?.date===state.date?n.rows.length+" 只":"—")+
      metric("价格提醒",(state.rules||[]).length+" 只")+'</div>'+
      '<div class="actions">'+btn("page:2","查看竞价")+btn("page:3","设置提醒")+'</div>')+
    card(line("涨幅 2%～4%",btn("history","历史快照"))+
      '<p>按开盘后涨幅排序，剔除 ST、退市标记和涨停。与旧回测策略独立，排名不等于买入。</p>'+
      (view?'<small>'+ (fresh?"最新":"留档")+" · "+h(view.date)+" "+h(stamp)+" · "+view.count+"/"+view.total+" 有效</small>"+
       windowRows(view,false):'<p>尚无双窗记录。首个交易日采集后可查看。</p>'))+
    card(line("历史买入拆解",btn("hold","逐笔查看"))+
      '<p>动态连板续持 · 常规模拟</p><div class="metrics">'+metric("成交","129 笔")+metric("未成交","99 笔")+metric("三连板捕获","2 / 929")+'</div><p>2025.07 – 2026.12　旧版历史研究，独立于今日观察。</p>')+
    '<a href="/desk/" class="research">研究工作台　·　复盘、课堂与完整数据　›</a>';
}
function windowRows(view, archived) {
  if(!view.rows.length) return "<p>没有符合条件的股票</p>";
  const row=(r,i)=>'<button class="window-row" data-a="window:'+ (archived?"a":"c")+i+'"><small>'+String(i+1).padStart(2,"0")+'</small><span>'+h(r.name)+'<small>'+h(r.ts_code)+'</small></span><span>'+num(r.price)+'<small>价格</small></span><span class="up">'+pct(r.gain)+'<small>开盘后 +'+pct(r.drive)+'</small></span></button>';
  return view.rows.slice(0,5).map(row).join("")+(view.rows.length>5?'<details><summary>展开全部 '+view.rows.length+' 只</summary>'+view.rows.slice(5).map((r,i)=>row(r,i+5)).join("")+'</details>':"");
}
function lotSummary(){
  const rows=state.lots.rows;
  const locked=rows.filter(r=>r.date===state.date).length;
  return '<p>隔夜 '+(rows.length-locked)+' 批　·　当日锁定 '+locked+' 批</p>';
}
function lotsCard(){
  return card(line("持仓手记",btn("lot:","记录批次"))+
    '<p>手动核对剩余股数。隔夜数量仅按日期估算，实际可卖以券商为准。</p>'+lotSummary()+
    state.lots.rows.map(r=>'<section><div>'+h(r.code)+'　'+r.qty+' 股<small>'+h(r.date)+' · 成本 '+num(r.cost/100)+'</small><small>'+
      (r.date===state.date?"今日锁定":"隔夜 · 待核对")+'</small></div>'+btn("lot:"+r.id,"核对")+
      btn("edit:"+r.code,"提醒")+'</section>').join(""));
}
function lotEditor(id){
  const {version,rows}=state.lots;
  const r=rows.find(i=>i.id===id);
  const d=r?.date||state.date;
  popup(r?"核对剩余数量":"记录持仓",'<form id="lotForm">'+
    '<label>主板代码<input name="ticker" required pattern="(60|00)[0-9]{4}" inputmode="numeric" value="'+h(r?.code.slice(0,6)||"")+'" '+(r?"readonly":"")+'></label>'+
    '<label>买入日<input name="day" type="date" required value="'+d.slice(0,4)+'-'+d.slice(4,6)+'-'+d.slice(6)+'" '+(r?"readonly":"")+'></label>'+
    '<label>每股成本<input name="price" type="number" min="0.01" step=".01" required value="'+(r?num(r.cost/100):"")+'" '+(r?"readonly":"")+'></label>'+
    '<label>剩余股数<input name="qty" type="number" min="'+(r?0:1)+'" required value="'+(r?.qty??"")+'"></label>'+
    (r?"<p>填 0 将移除该批手记。</p>":"")+'<button class="primary">保存手记</button></form>');
  const form=$("#lotForm");
  form.onsubmit=async e=>{
    e.preventDefault();
    const a=new FormData(form), c=a.get("ticker"), qty=Number(a.get("qty"));
    if(!qty&&!confirm("移除这批手记？"))return;
    try{
      const book=await api("lots",{id,version,code:c+(c.startsWith("60")?".SH":".SZ"),
        date:a.get("day").replaceAll("-",""),cost:Math.round(Number(a.get("price"))*100),qty});
      if(!state)return;
      state.lots=book;
      modal.close();render();
    }catch{toast("保存失败，请核对交易日、股数或刷新后重试");}
  };
}
async function holdReview() {
  const rows=await api("hold-trace");
  if(!state)return;
  popup("历史买入拆解",'<p>先看当时入选理由，展开结果核对成交。榜单各自排序。</p>'+
    '<input type="search" id="holdFilter" aria-label="日期或股票代码" placeholder="日期、代码或策略，例如 600743">'+
    '<div class="actions">'+btn("holdFilled","成交")+btn("holdMiss","未成交")+btn("holdAll","全部")+'</div><div id="holdList"></div>');
  const status={sealed_935:"已封板",cash_or_lot:"资金或整手限制",held_or_full:"已持有或仓位已满",risk:"风控拦截",unfilled:"未满足成交条件"};
  let mode="filled";
  const filter=$("#holdFilter");
  const render=()=>{
    const q=filter.value.trim().toUpperCase().replaceAll("-","");
    const matched=rows.filter(r=>(mode==="all" || !!r.buy===(mode==="filled")) &&
      [r.day,r.code,r.title,r.time].some(v=>v.includes(q))).reverse();
    $("#holdList").innerHTML='<p>共 '+matched.length+' 笔</p>'+matched.map(r=>card(
      line(h(r.code),'<small class="gold">'+h(r.title)+'</small>')+
      '<small>'+h(r.day)+'　'+h(r.time)+'</small><p>'+h(r.why)+'</p>'+
      '<details><summary>查看模拟结果</summary>'+
      (r.buy?'<p>买入　'+h(r.buy)+'</p>'+r.exits.map(x=>'<p>卖出　'+h(x)+'</p>').join("")+
        line("净损益",num(r.pnl)+" 元"):'<p>'+h(status[r.status]||r.status)+'</p>')+
      '</details>')).join("");
  };
  filter.oninput=render;
  for(const [id,v] of [["Filled","filled"],["Miss","miss"],["All","all"]]){
    modal.querySelector('[data-a="hold'+id+'"]').onclick=e=>{e.stopPropagation();mode=v;render()};
  }
  render();
  modal.scrollTop=0;
}
let archivedView;
function windowInfo(id) {
  const archived=id[0]==="a", v=archived?archivedView:state.window_view;
  const r=v.rows[Number(id.slice(1))];
  popup(h(r.name)+"　"+h(r.ts_code),'<p>'+h(v.date)+" · "+h(v.at.slice(11,19))+"　腾讯行情</p>"+
    line("涨幅",signed(r.gain))+line("开盘后",signed(r.drive))+
    line("昨收 / 开盘",num(r.prev_close)+" / "+num(r.open))+
    line("现价 / 涨停价",num(r.price)+" / "+num(r.limit_up))+
    '<p>现价高于开盘价且涨幅在 2%～4%。低开反弹也可能排在前列，不能据此判断有资金持续流入。</p>'+
    '<small>行情时间 '+h(r.quote_time)+" · "+h(v.version)+'</small>'+
    (archived?btn("snapshot:"+v.id,"返回该分钟"):btn("edit:"+r.ts_code,"加入盯盘","primary")));
}
async function windowHistory(date=state.window_view?.date||state.date,key="") {
  if(!/^\d{8}$/.test(date))return toast("请选择日期");
  const z=await api("windows?date="+date+"&key="+key);
  if(!state) return;
  archivedView=z.snapshot;
  popup("历史实时选股",'<div class="actions"><input aria-label="回放日期" type="date" id="historyDay" value="'+date.slice(0,4)+"-"+date.slice(4,6)+"-"+date.slice(6)+'">'+btn("lookup","查询")+'</div>'+
    (z.snapshot?'<p>留档 · '+h(z.snapshot.at.slice(11,19))+'</p>'+windowRows(z.snapshot,true)+btn("snapshot:"+date,"全部时点"):
      z.keys.length?'<p>只显示实际采集成功的分钟</p>'+z.keys.map(k=>btn("snapshot:"+k,k.slice(8,10)+":"+k.slice(10))).join(" "):"<p>当天没有快照，未使用其他日期填充。</p>"));
  modal.scrollTop=0;
}
