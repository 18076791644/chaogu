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
    card(line("交易计划",'<small class="gold">仅观察</small>')+
      '<p>双窗模型历史测试未通过，未生成买卖计划。自设提醒独立运行。</p>'+
      '<div class="metrics">'+metric("竞价合格轮数",state.auction?.date===state.date?Object.values(state.auction.rounds||{}).filter(x=>x.ok).length+" / 58":"—")+
      metric("竞价入榜",n?.date===state.date?n.rows.length+" 只":"—")+
      metric("价格提醒",(state.rules||[]).length+" 只")+'</div>'+
      '<div class="actions">'+btn("page:2","查看竞价")+btn("page:3","设置提醒")+'</div>')+
    card(line("涨幅 2%～4%",btn("history","历史快照"))+
      '<p>按开盘后涨幅排序，剔除 ST、退市标记和涨停。与旧回测策略独立，排名不等于买入。</p>'+
      (view?'<small>'+ (fresh?"最新":"留档")+" · "+h(view.date)+" "+h(stamp)+" · "+view.count+"/"+view.total+" 有效</small>"+
       windowRows(view,false):'<p>尚无双窗记录。首个交易日采集后可查看。</p>'))+
    '<a href="/desk/" class="research">研究工作台　·　复盘、课堂与完整数据　›</a>';
}
function windowRows(view, archived) {
  if(!view.rows.length) return "<p>没有符合条件的股票</p>";
  const row=(r,i)=>'<button class="window-row" data-a="window:'+ (archived?"a":"c")+i+'"><small>'+String(i+1).padStart(2,"0")+'</small><span>'+h(r.name)+'<small>'+h(r.ts_code)+'</small></span><span>'+num(r.price)+'<small>价格</small></span><span class="up">'+pct(r.gain)+'<small>开盘后 +'+pct(r.drive)+'</small></span></button>';
  return view.rows.slice(0,5).map(row).join("")+(view.rows.length>5?'<details><summary>展开全部 '+view.rows.length+' 只</summary>'+view.rows.slice(5).map((r,i)=>row(r,i+5)).join("")+'</details>':"");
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
