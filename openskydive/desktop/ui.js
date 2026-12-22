const $=id=>document.getElementById(id);
const glyph={
 mail:"M3 5h18v14H3z M3 6l9 7 9-7",stock:"M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5 M12 12v10 M7 5l10 5",
 files:"M2 6a2 2 0 0 1 2-2h6l3 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2z M2 10h20",
 desk:"M3 10L21 3l-7 18-3-8z M11 13L21 3",down:"M6 9l6 6 6-6",close:"M6 6l12 12M6 18L18 6",min:"M5 12h14",
 reset:"M3 11a9 9 0 1 1 2 7 M3 4v7h7",check:"M4 12l5 5L20 6",arrow:"M5 12h14m-6-6 6 6-6 6",
 file:"M5 3h10l4 4v14H5z M14 3v5h5 M8 12h8m-8 4h6",pause:"M8 5v14M16 5v14",play:"M6 4l13 8-13 8z",
 swap:"M4 7h16l-5-5M20 17H4l5 5",help:"M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9 9a3 3 0 0 1 6 0c0 2-3 2-3 5m0 3v.1",
 clip:"M20 11l-8 8a6 6 0 0 1-8-8l9-9a4 4 0 0 1 6 6l-9 9a2 2 0 0 1-3-3l8-8",
 clock:"M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v6l4 2",logo:"M3 7l9-4 9 4-9 4z M3 12l9 4 9-4 M3 17l9 4 9-4"
};
const apps={mail:["收件箱","#4098ff","#1c61de"],stock:["库存","#1ac29f","#048575"],files:["资料库","#ffa84b","#de7123"],desk:["调度台","#9279fa","#5445d0"]};
const icon=(id,n=19)=>'<svg width="'+n+'" height="'+n+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+glyph[id]+'"/></svg>';
const badge=(id,n=19)=>'<span class="ic" style="--c:'+apps[id][1]+';--d:'+apps[id][2]+'">'+icon(id,n)+'</span>';
const esc=x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const btn=(key,body,cls="",disabled=false)=>'<button type="button" data-action="'+key+'" class="'+cls+'" '+(disabled?"disabled":"")+'>'+body+'</button>';
const label=(body,style="")=>'<span class="pill '+style+'">'+body+'</span>';
const options=(data,value)=>data.map(([key,name])=>'<option value="'+key+'" '+(String(value)===String(key)?"selected":"")+'>'+name+'</option>').join("");
const field=(caption,html)=>'<div class="field"><span>'+caption+'</span>'+html+'</div>';
const time=ms=>new Date(36000000+ms).toISOString().slice(11,19);
const qs=new URLSearchParams(location.search);
const manual=qs.get("manual")==="1";
let world,s,f,windows,stack,drag,scale,last=performance.now();
let layoutSeed=Number(qs.get("layout"))>>>0;
let coords,dockOrder;
function arrange(){
 coords=[[21,22],[84,29],[24,77],[69,79]];
 dockOrder=Object.keys(apps);
 if(!layoutSeed){
   $("desktop").classList.remove("flip-search","flip-actions","flip-form","flip-dialog");
   $("dock").style.left="";
   return
 }
 let k=layoutSeed;
 function pick(n){
   k=(Math.imul(k,1664525)+1013904223)>>>0;
   return Math.floor(k/4294967296*n)
 }
 for(const a of [dockOrder,coords]){
   for(let i=a.length-1;i>0;i--){const j=pick(i+1);[a[i],a[j]]=[a[j],a[i]]}
 }
 for(const p of coords){p[0]+=pick(13)-6;p[1]+=pick(11)-5}
 windows.stock=[18+pick(545),58+pick(54),855,630];
 windows.files=[14+pick(600),58+pick(35),806,675];
 for(const name of ["search","actions","form","dialog"]){
   $("desktop").classList.toggle("flip-"+name,!!pick(2))
 }
 $("dock").style.left=(32+pick(37))+"%";
}
function fit(){
 scale=Math.min(innerWidth/1440,innerHeight/900);
 $("desktop").style.transform="translate("+((innerWidth-1440*scale)/2)+"px,"+((innerHeight-900*scale)/2)+"px) scale("+scale+")"
}
addEventListener("resize",fit);fit();
$("terrain").innerHTML=Array.from({length:55},(_,i)=>'<path d="M-100 '+(340+i*14)+' C180 '+(70+i*13)+' 320 '+(990+i*10)+' 779 '+(467+i*11)+' S1240 '+(-140+i*8)+' 1550 '+(95+i*13)+'" stroke="#a6f2ef" opacity=".48" fill="none"/>').join("");
function init(seed,type){
 world=createWorld(seed,type);s=world.s;f=s.form;
 const flip=seed%3===0,j=()=>world.rand(39)-19;
 windows={mail:[flip?901:68,101+j(),470,665],desk:[flip?68:575,97+j(),795,672],
          stock:[430+j(),131+j(),855,630],files:[500+j(),103+j(),806,675]};
 arrange();stack=["mail","desk"];drag=null;last=performance.now();render()
}
function openApp(id){
 stack=stack.filter(x=>x!==id);stack.push(id);
}
function heading(){
 $("toolbar").innerHTML='<div class="brand">'+icon("logo",26)+'云港 <em>OPENSKYDIVE</em></div><div class="bar"></div>'+
 btn("scenario",s.type[1]+icon("down",15),"pick")+'<span class="mono" style="opacity:.73">#'+s.seed+'</span><div class="grow"></div>'+
 '<i class="live" style="'+(s.paused?"background:#ffd46a":"")+'"></i>'+(s.paused?"已暂停":s.done?"已完成":"仿真中")+
 btn("pause",icon(s.paused?"play":"pause",16)+(s.paused?"恢复":"暂停"),"",s.done)+
 btn("reroute",icon("swap",17)+"改派","",s.recall||s.status!=="draft"||s.paused||s.done)+
 btn("reset",icon("reset",17)+"重置")+btn("help",icon("help",19))+
 '<div class="bar"></div><time id="clock">'+time(s.now)+'</time>';
 $("toolbar").querySelector('[data-action="help"]').setAttribute("aria-label","操作帮助")
 if(manual)$("toolbar").querySelectorAll("button:not([data-action=help])").forEach(b=>b.disabled=true);
}
function dock(){
 $("dock").innerHTML=dockOrder.map(id=>btn("open-"+id,badge(id,25)+apps[id][0],(stack.includes(id)?"open ":"")+(stack.at(-1)===id?"front":""))).join("")
}
function inbox(){
 const list=world.requirements(),count=list.filter(r=>r[1]).length;
 const product=goods[s.product][0],title=s.recall?"撤回运单并归档":s.split?"跨仓合并补发":"站点调拨申请";
 let brief=s.recall?"请撤回发往 <strong>"+stations[s.site]+"</strong> 的运单。用当前凭证核对封签码，释放库存，再将该凭证移至「撤单记录」。":
 "请"+(s.split?"合并不同仓库的库存，":"")+"将 <strong>"+s.qty+" 件"+product+"</strong> 发往 <strong>"+stations[s.site]+"</strong>。请核对凭证版本并填写封签码。"+(s.split?"发出后将回执归档至「签收记录」。":"");
 if(s.changed)brief="<strong>改派通知</strong>　请将 "+s.qty+" 件"+product+" 改发至 <strong>"+stations[s.site]+"</strong>。保留库存，改用 R"+s.rev+" 凭证和新封签码。"+(s.split?"回执归入「签收记录」。":"");
 return '<div class="pad"><div class="row space"><h2>'+title+'</h2>'+label(s.changed?"已更新":s.recall?"待撤回":"待处理",s.changed?"warn":"")+'</div>'+
 '<div class="row" style="margin-top:19px"><span class="avatar">周</span><div><h3>周宁 <small> · 运营调度组</small></h3><small>发给我 · 今日 10:00</small></div></div>'+
 '<p class="letter">'+brief+'</p><div class="fact"><div><small>运单编号</small><b class="mono">'+s.order+'</b></div><div><small>物品编码</small><b class="mono">'+goods[s.product][1]+'</b></div><div><small>有效版本</small><b class="mono">R'+s.rev+'</b></div></div>'+
 '<div class="row space" style="margin-top:22px"><h3>任务进度</h3><small>'+count+' / '+list.length+'</small></div><div class="progress"><div style="width:'+count*100/list.length+'%"></div></div>'+
 list.map(([name,ok])=>'<div class="check '+(ok?"checked":"")+'"><span class="tick '+(ok?"complete":"")+'">'+(ok?icon("check",14):"")+'</span>'+name+'</div>').join("")+
 '<div class="history"><h3>操作记录</h3><div class="log">'+s.events.slice().reverse().map(e=>'<div class="'+e.tone+'"><time>'+time(e.time)+'</time>'+esc(e.message)+'</div>').join("")+'</div></div></div>'
}
function map(){
 const point=coords[Number(f.target)],dx=f.target!==""&&point;
 let path=dx?'M336 111 Q'+((336+point[0]*7)/2)+' '+(point[1]*2.32+20)+' '+(point[0]*7)+' '+(point[1]*2.32):"";
 return '<div class="route"><svg viewBox="0 0 700 232" preserveAspectRatio="none">'+
 '<defs><pattern id="blocks" patternUnits="userSpaceOnUse" width="64" height="47" patternTransform="rotate(-24)"><rect width="64" height="47" fill="#e5e9df"/><path d="M0 0H64V47H0ZM35 0V47M0 22H64" fill="none" stroke="#fafbf8" stroke-width="3"/></pattern></defs>'+
 '<rect width="700" height="232" fill="url(#blocks)"/><path d="M-10 52Q71 87 91 105L48 153 0 145ZM131 231L202 159 266 177 243 237ZM345 -8L443 0 405 45 367 40ZM520 191L592 134 659 202 634 240 533 241Z" fill="#c5e1c7"/>'+
 '<path d="M205 -20C260 69 249 64 315 117S347 180 412 269M505 -20Q463 50 480 90T444 162T423 255M-6 204L185 124 272 104 426 112 538 74 711 108M10 21L157 81 312 57 520 171 731 137" stroke="#d4dacf" stroke-width="12" fill="none"/>'+
 '<path d="M205 -20C260 69 249 64 315 117S347 180 412 269M505 -20Q463 50 480 90T444 162T423 255M-6 204L185 124 272 104 426 112 538 74 711 108M10 21L157 81 312 57 520 171 731 137" stroke="#fffdf6" stroke-width="8" fill="none"/>'+
 '<path d="M-20 144Q36 141 70 156T208 138T363 127T518 110T680 90L720 82" stroke="#a5d4ed" stroke-width="26" fill="none"/>'+
 '<path d="M24 123L191 209 331 155 483 139 659 203M10 45L315 174 437 69 571 37 690 5" fill="none" stroke="#fff" stroke-width="7"/>'+
 '<path d="M-10 35Q232 0 358 77T630 52L727 20" fill="none" stroke="#f3c786" stroke-width="6"/>'+
 (dx?'<path d="'+path+'" fill="none" stroke="#fff" stroke-width="8"/><path d="'+path+'" fill="none" stroke="#2264e4" stroke-width="4" stroke-dasharray="7 5"/>':"")+
 '</svg><button class="hub" style="left:48%;top:48%" tabindex="-1">云港中心</button>'+
 coords.map(([x,y],i)=>'<button style="left:'+x+'%;top:'+y+'%" data-action="site-'+i+'" class="'+(f.target===String(i)?"dest":"")+'">'+stations[i]+'</button>').join("")+
 '<div class="maptext">'+(dx?"已选择目的地":"点击站点选择目的地")+'</div></div>'
}
function dispatch(){
 const sent=s.status==="sent",locked=s.status!=="draft",ready=world.reserved()===s.qty;
 return '<div class="inner"><div class="pad"><div class="row space"><div class="row"><h2>运单调度</h2><span class="mono muted">'+s.order+'</span></div>'+
 label(sent?"已发出":locked?"已撤回":"草稿",sent?"good":"")+'</div>'+map()+
 '<div class="form">'+field("收货站点",'<select data-field="target" aria-label="收货站点" '+(locked?"disabled":"")+'>'+options([["","请选择收货站点"],...stations.map((n,i)=>[i,n])],f.target)+'</select>')+
 field("库存预留",btn("open-stock","<b>"+goods[s.product][1]+"　"+world.reserved()+" / "+s.qty+" 件</b>"+icon(ready?"check":"arrow"),"fieldbutton"))+
 field("随单凭证",btn("open-files",icon("clip",17)+"<b>"+(f.attached||"从资料库关联")+"</b>"+icon("arrow",16),"fieldbutton"))+
 field("封签码",'<input type="text" inputmode="numeric" data-field="code" aria-label="封签码" maxlength="4" placeholder="凭证上的 4 位数字" value="'+esc(f.code)+'" '+(locked&&!s.recall?"disabled":"")+'>')+
 '</div><div style="margin-top:19px" class="note">'+(s.recall?"撤回前，请先在资料库核对有效版本的封签码。":"确认前请以收件箱中的最新通知为准。更改站点后请重新核对凭证。")+'</div></div>'+
 '<div class="actions"><small>'+icon("clock",16)+'　'+(s.pending?"正在同步":"已保存至本地模拟空间")+'</small><div class="grow"></div>'+btn("open-files","查看资料库","outline")+
 (s.recall?btn("ask-recall","申请撤回","primary",!sent):btn("ask-send","复核运单 "+icon("arrow",17),"primary",locked))+'</div></div>'
}
function stockRows(){
 return s.lots.filter(l=>(l.id+l.depot+goods[l.sku].join("")).toLowerCase().includes(f.search.toLowerCase())).map(l=>{
  const n=s.held[l.id]||0;
  return '<tr tabindex="0" data-action="lot-'+l.id+'" class="'+(l.id===f.lot?"selected":"")+'"><td><strong>'+l.id+'</strong></td><td>'+goods[l.sku][0]+'<small>'+goods[l.sku][1]+'</small></td><td>'+l.depot+'</td><td>'+(l.stock-n)+'</td><td>'+n+'</td><td>'+label(l.frozen?"冻结":l.stock===n?"已满":"可用",l.frozen?"warn":"good")+'</td></tr>'
 }).join("")||'<tr><td class="empty" colspan="6">未找到匹配批次</td></tr>'
}
function inventory(){
 return '<div class="row space pad"><h2>库存预留</h2>'+label(s.order+"　已预留 "+world.reserved()+" / "+s.qty+" 件")+'</div>'+
 '<div class="search"><input data-field="search" aria-label="查找库存" placeholder="搜索物品、编码、批次或仓库" value="'+esc(f.search)+'"><span class="grow"></span><small>选择可用批次，可分次预留</small></div>'+
 '<div class="scroll"><table><thead><tr><th>批次</th><th>物品</th><th>所属仓库</th><th>可用</th><th>本单</th><th>状态</th></tr></thead><tbody id="lots">'+stockRows()+'</tbody></table></div>'+
 '<div class="actions">'+btn("ask-release","释放全部","outline",!world.reserved())+'<span class="grow"></span><span class="mono">'+(f.lot||"未选择批次")+'</span><input data-field="quantity" style="width:105px" inputmode="numeric" maxlength="3" aria-label="预留数量" placeholder="数量" value="'+esc(f.quantity)+'">'+btn("reserve","预留库存","primary",s.recall||s.status!=="draft")+btn("open-desk","调度台 "+icon("arrow",16),"soft")+'</div>'
}
function fileRows(){
 return s.files.filter(d=>(d.key+(d.receipt?"回执":"凭证")).toLowerCase().includes(f.fileSearch.toLowerCase())).map(d=>
 '<tr tabindex="0" data-action="file-'+d.key+'" class="'+(d.key===f.selected?"selected":"")+'"><td><div class="row"><span style="color:#2971d9">'+icon("file",22)+'</span><div>'+d.key+'<small>'+(d.receipt?"签收回执":"运输凭证")+'</small></div></div></td><td>R'+d.rev+'</td><td>'+({inbox:"工作区",recall:"撤单记录",receipts:"签收记录"}[d.folder])+'</td><td>'+btn("read-"+d.key,"打开","link")+'</td></tr>').join("")||'<tr><td colspan="4" class="empty">没有匹配的文件</td></tr>'
}
function files(){
 return '<div class="pad row space"><h2>资料库</h2><small>本地文档　/　全部 '+s.files.length+' 份</small></div><div class="search"><input data-field="fileSearch" aria-label="查找文件" placeholder="输入运单编号或文件名" value="'+esc(f.fileSearch)+'"><div class="grow"></div><small>打开凭证查看封签码</small></div>'+
 '<div class="scroll"><table><thead><tr><th style="width:43%">文件名</th><th style="width:14%">版本</th><th>目录</th><th style="width:14%">预览</th></tr></thead><tbody id="files">'+fileRows()+'</tbody></table></div>'+
 '<div class="actions"><small>选中　'+(f.selected||"无")+'</small><div class="grow"></div>'+btn("ask-archive","移动归档","outline",!f.selected)+btn("attach","关联运单","primary",!f.selected||s.status!=="draft")+btn("open-desk","调度台","soft")+'</div>'
}
