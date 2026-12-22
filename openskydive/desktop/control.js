const names={send:"发送运单",recall:"撤回运单",archive:"移动归档",release:"释放库存",reserve:"预留库存"};
function modal(){
 const m=s.modal;
 if(!m)return "";
 const close=btn("dismiss","返回","outline"),okay=btn("dismiss","知道了","primary");
 const dialog=(title,body,buttons=okay)=>'<div class="dialog" role="dialog" aria-label="'+title+'"><h2>'+title+'</h2>'+body+'<div class="buttons">'+buttons+'</div></div>';
 switch(m.kind){
 case "update":return dialog("目的地已变更","<p>周宁更新了调度要求。目的地改为 <b>"+stations[s.site]+"</b>，请改用 <b>R"+s.rev+"</b> 凭证，重新核对封签码。</p><div class='note'>已保留库存及原草稿。旧版请求不会生效。</div>",btn("dismiss","我已收到","primary"));
 case "retry":return dialog("库存同步超时","<p>本次预留没有生效。请核对库存数量，再重试一次。</p>",btn("dismiss","返回库存","primary"));
 case "pause":return dialog("任务已暂停","<p>所有待处理请求都已撤销，已完成的操作会保留。</p>",manual?"等待调度员恢复":btn("pause","恢复任务","primary"));
 case "review":{
  let desc={send:"将 "+world.reserved()+" 件"+goods[s.product][0]+" 发送至 "+(stations[f.target]||"未选择站点")+"。<br>凭证　"+(f.attached||"尚未选择"),
    release:"将释放此单所有批次的预留库存。",recall:"确认撤回 "+s.order+"？撤回后仍需手动释放库存。",archive:"将 "+f.selected+" 归入指定目录。"}[m.op];
  if(m.op==="archive")desc+='<select data-field="folder" aria-label="归档目录">'+options([["","选择归档目录"],["recall","撤单记录"],["receipts","签收记录"]],f.folder)+'</select>';
  return dialog("确认"+names[m.op],"<p>"+desc+"</p>",close+btn("confirm","确认"+names[m.op],"primary"))
 }
 case "read":{
  const d=s.files.find(x=>x.key===f.selected);
  return dialog(d.receipt?"签收回执":"运输凭证",'<div class="doc"><div class="row space"><strong class="mono">'+d.key+'</strong>'+label("R"+d.rev)+'</div><p>运单编号　'+d.id+'<br>接收站点　'+stations[d.site]+'</p>'+
   (d.receipt?label("已签收","good"):'<small>封签码</small><div class="code">'+d.code+'</div>')+'</div>',close+
   (s.pending||d.receipt||s.status!=="draft"?btn("open-desk","前往调度台","primary"):btn("attach","关联至调度台","primary")))
 }
 case "help":return dialog("操作指南","<p>读收件箱中的最新要求。点击底部应用切换窗口，拖动标题栏移动窗口。库存需选中批次再填数量，资料库里点击「打开」查看凭证。</p><p>发出操作后等待结果。顶部「改派」可随时更新尚未发出的运单，「暂停」会打断待处理请求。</p><div class='note'>此页面只操作模拟数据。数字键 1–4 切换应用，Esc 返回，输入框中按 Enter 提交。</div>");
 case "scenario":return dialog("切换任务",'<p>选择下方任务后生效。保留订单编号种子可以单独更换布局。</p>'+
   '<div class="row"><label>订单种子<input id="seed" type="number" min="1" max="999999" aria-label="场景种子" value="'+s.seed+'"></label>'+
   '<label>布局编号（0 为标准）<input id="layout" type="number" min="0" max="999999" value="'+layoutSeed+'"></label></div>'+
   tasks.map(([key,name,desc],i)=>btn("start-"+key,label("0"+(i+1))+'<span><strong>'+name+'</strong><small>'+desc+'</small></span>',"menuitem")).join(""),close);
 case "reset":return dialog("重新开始？","<p>当前进度会清空。可以复现相同任务，或随机生成新的订单和布局。</p>",close+btn("again","相同种子","soft")+btn("new","随机新单","primary"));
 case "win":return dialog("任务完成",'<p>'+s.order+' · '+s.type[1]+' 已完成。</p><div class="fact"><div><small>请求次数</small><b>'+s.attempts+'</b></div><div><small>校验失败</small><b>'+s.errors+'</b></div><div><small>过期拦截</small><b>'+s.invalidated+'</b></div></div>',btn("dismiss","查看桌面","outline")+(manual?"":btn("scenario","切换场景","primary")+btn("new","下一单","soft")));
 }
 return ""
}
function status(){
 $("clock").textContent=time(s.now);
 $("toast").textContent=s.notice;
 if(s.pending){
  const p=s.pending,progress=Math.max(0,1-(p.end-s.now)/(p.op==="send"?1850:740));
  $("wait").innerHTML='<div class="waittext">正在'+names[p.op]+' …</div><div class="meter" style="width:'+(100*progress)+'%"></div>'
 }else $("wait").innerHTML=""
}
function render(){
 const offsets={};document.querySelectorAll(".window").forEach(el=>{
   offsets[el.dataset.app]=[el.querySelector(".content").scrollTop,el.querySelector(".scroll")?.scrollTop||0]});
 heading();dock();
 $("windows").innerHTML=stack.map((id,i)=>{
  const [x,y,w,h]=windows[id];
  return '<article class="window" data-app="'+id+'" style="left:'+x+'px;top:'+y+'px;width:'+w+'px;height:'+h+'px;z-index:'+(10+i)+'">'+
   '<div class="titlebar">'+badge(id)+apps[id][0]+'<div class="grow"></div>'+
   '<button data-action="hide-'+id+'" title="最小化">'+icon("min")+'</button><button data-action="hide-'+id+'" class="close" title="关闭窗口">'+icon("close")+'</button></div>'+
   '<div class="content">'+({mail:inbox,desk:dispatch,stock:inventory,files})[id]()+'</div></article>'
 }).join("");
 document.querySelectorAll(".window").forEach(el=>{
   const old=offsets[el.dataset.app];if(old){el.querySelector(".content").scrollTop=old[0];if(el.querySelector(".scroll"))el.querySelector(".scroll").scrollTop=old[1]}
 });
 $("veil").innerHTML=modal();status();
 // Keep navigation live while a request is in flight. Only one write may be pending.
 if(s.pending) $("windows").querySelectorAll('input[data-field="quantity"],input[data-field="code"],select,button:not([data-action^="open-"],[data-action^="hide-"],[data-action^="read-"])').forEach(b=>b.disabled=true);
 $("windows").inert=!!s.modal||s.paused;
 $("dock").inert=$("windows").inert
}
function tick(ms){
 const was=s.pending,dialog=s.modal;world.step(ms);
 if(was!==s.pending||dialog!==s.modal)render();else status()
}
function action(key){
 const [op,id]=key.split("-"),rest=key.slice(op.length+1);
 if(key==="pause"){
   if(world.intervene(s.paused?"resume":"pause"))s.modal=s.paused?{kind:"pause"}:null
 }else if(key==="reroute"){
   world.intervene("reroute")
 }else if(["help","scenario","reset"].includes(key)){s.modal={kind:key}}
 else if(op==="start"){
   const seed=Number($("seed")?.value),layout=Number($("layout")?.value);
   if(Number.isInteger(layout)&&layout>=0&&layout<=999999)layoutSeed=layout;
   init(Number.isInteger(seed)&&seed>0&&seed<=999999?seed:s.seed,id);return
 }
 else if(key==="new"||key==="again"){init(key==="new"?s.seed%999999+1:s.seed,s.type[0]);return}
 else if(key==="dismiss"){s.modal=s.paused?{kind:"pause"}:null}
 else if(!s.paused){
   if(op==="open"){s.modal=null;openApp(id)}
   else if(op==="hide")stack=stack.filter(x=>x!==id);
   else if(!s.done&&!s.pending){
    if(op==="site"&&s.status==="draft")f.target=id;
    if(op==="lot")f.lot=rest;
    if(op==="file"||op==="read"){f.selected=rest;if(op==="read")s.modal={kind:"read"}}
    if(key==="attach"&&s.status==="draft"){
      s.modal=null;
      if(s.files.find(x=>x.key===f.selected)?.receipt)world.note("回执不能作为运输凭证","error");
      else if(f.selected){f.attached=f.selected;openApp("desk")}
    }
    if(key==="reserve")world.request("reserve");
    if(op==="ask")s.modal={kind:"review",op:id};
    if(key==="confirm"&&s.modal?.kind==="review"){const request=s.modal.op;s.modal=null;world.request(request)}
   }else if(op==="read"){f.selected=rest;s.modal={kind:"read"}}
 }
 render()
}
document.addEventListener("click",ev=>{
 const b=ev.target.closest("[data-action]");if(b&&!b.disabled)action(b.dataset.action)
});
document.addEventListener("input",ev=>{
 const el=ev.target,field=el.dataset.field;if(!field)return;
 if(field==="quantity"||field==="code")el.value=el.value.replace(/\D/g,"");
 f[field]=el.value;
 if(field==="search")$("lots").innerHTML=stockRows();
 if(field==="fileSearch")$("files").innerHTML=fileRows()
});
document.addEventListener("change",ev=>{if(ev.target.dataset.field==="target"){f.target=ev.target.value;render()}});
document.addEventListener("keydown",ev=>{
 if(ev.key==="Escape"&&s.modal&&s.modal.kind!=="pause"){action("dismiss");return}
 if(ev.isComposing||ev.ctrlKey||ev.metaKey||ev.altKey)return;
 if(ev.key==="Enter"){
   if(ev.target.matches("tr[data-action]"))action(ev.target.dataset.action);
   if(ev.target.dataset.field==="quantity")action("reserve");
   if(ev.target.dataset.field==="code")action(s.recall?"ask-recall":"ask-send");
 }
 if(s.modal||ev.target.matches("input,select"))return;
 if("1234".includes(ev.key)&&ev.key.length===1)action("open-"+Object.keys(apps)[Number(ev.key)-1])
});
document.addEventListener("pointerdown",ev=>{
 const el=ev.target.closest(".window");if(!el||s.modal)return;
 const id=el.dataset.app;
 if(id!==stack.at(-1)){
  openApp(id);dock();
  document.querySelectorAll(".window").forEach(x=>x.style.zIndex=10+stack.indexOf(x.dataset.app))
 }
 if(ev.target.closest(".titlebar")&&!ev.target.closest("button")){
  drag={id,el,dx:ev.clientX/scale-windows[id][0],dy:ev.clientY/scale-windows[id][1]};
  el.setPointerCapture(ev.pointerId)
 }
});
document.addEventListener("pointermove",ev=>{
 if(!drag)return;
 const {id,el,dx,dy}=drag,w=windows[id];
 w[0]=Math.round(Math.max(0,Math.min(1440-w[2],ev.clientX/scale-dx)));
 w[1]=Math.round(Math.max(55,Math.min(800-w[3],ev.clientY/scale-dy)));
 el.style.left=w[0]+"px";el.style.top=w[1]+"px"
});
for(const e of ["pointerup","pointercancel","lostpointercapture"])document.addEventListener(e,()=>drag=null);
init(Math.min(999999,Math.max(1,Number(qs.get("seed"))|0||4217)),qs.get("task")||"reroute");
if(manual){
 // Scoring and external events are exposed only to the benchmark harness.
 window.sim={step:tick,score:worldScore,redirect:site=>{
  const changed=world.intervene("reroute",site);
  if(changed)render();
  return changed
 },signal:kind=>{
  if(kind==="reroute")action("reroute");
  else if((kind==="pause"&&!s.paused)||(kind==="resume"&&s.paused))action("pause");
 }};
 function worldScore(){return world.score()}
}else setInterval(()=>{let now=performance.now();tick(now-last);last=now},50);
