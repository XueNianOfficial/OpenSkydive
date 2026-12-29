"""A portable comparison of two display clocks. Reuses the L3 reader's base theme."""
from .language_replay_view import HTML as _READER

_THEME = _READER.split("<style>", 1)[1].split("</style>", 1)[0]
HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>同一段画面，两种时钟 · OpenSkydive</title><style>''' + _THEME + r'''
:root{--ink:#193948;--event:#00776b;--point:#aa4619}
.clockHeader{display:flex;align-items:center;justify-content:space-between;gap:10px}
#fact{color:#485e61}.clockGrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.methods{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:10px 0}
.methods button{display:flex;align-items:center;justify-content:center;gap:10px;min-height:42px;font-weight:600}.methods span{font-size:12px;font-weight:500;opacity:.9}
.twin{padding:13px 16px 12px}.clockHeader h2{font-size:16px}.outcome{border-radius:7px}.clockHeader .tag{font-weight:500}
.ruler{height:107px;position:relative;margin:13px 15px 4px 9px;background:repeating-linear-gradient(90deg,transparent 0 calc(10% - 1px),#e9eeee calc(10% - 1px) 10%)}
.ruler::before,.ruler::after{position:absolute;content:'';height:1px;left:0;right:0;background:#d4dddd;z-index:0}
.ruler::before{top:26px}.ruler::after{top:52px}
.ruler span,.ruler b,.ruler i{position:absolute;display:block;white-space:nowrap}
.refline{width:2px;height:78px;top:0;background:var(--point);z-index:2}.refline.lateRef{width:0;border-right:2px dashed #7a49ae;background:none}
.tick{height:8px;width:2px;top:69px;background:#809899;border-radius:2px}.eventBand{height:6px;background:#77c1b5;margin-top:-3px;border-radius:4px;min-width:2px;z-index:1}
.origin{width:10px;height:10px;border-radius:50%;background:#fff;border:2px solid var(--event);transform:translate(-50%,-50%);z-index:3}
.stored{width:8px;height:8px;background:var(--ink);transform:translate(-50%,-50%);z-index:4}.stored.selected{outline:2px solid #008470;outline-offset:2px}
.stored.estimated{background:#8756ac;border:1px solid white;transform:translate(-50%,-50%) rotate(45deg)}
.epoch{font-size:11px;bottom:4px;color:var(--faint)}.epoch.zero{right:-6px}.epoch.query{transform:translateX(-50%);color:var(--point);font-weight:650}
.num{font-size:11px;color:#065f53;transform:translate(-50%,-50%);font-weight:650}.num.late{color:#7a49ae}
.legend{display:flex;flex-wrap:wrap;align-items:center;gap:10px 16px;color:#495e60;font-size:12px;padding:0 3px 10px}
.legend span{display:flex;align-items:center;gap:5px}.legend i{display:inline-block;flex:none;width:10px;height:10px}.l1{border-radius:50%;border:2px solid var(--event)}.l2{background:var(--ink)}.l3{background:var(--point);width:2px!important}.l4{border-left:2px dashed #7a49ae;width:3px!important}.l5{background:#8756ac;transform:rotate(45deg)}.l6{background:#809899;width:2px!important;height:8px!important}
.cueRows{display:grid;gap:4px}.cue{display:grid;grid-template-columns:45px 1fr 1fr 1fr;gap:5px;align-items:center;font-size:12px;line-height:1.4;padding:4px;background:#f4f7f7;border-radius:7px;color:#4a6162}
.cue b{display:block;color:#182e30;font-size:13px;font-weight:650}.cue img{width:45px;border-radius:4px}.cue.focus{background:var(--wash)}
.resultRow{display:grid;grid-template-columns:140px 1fr;gap:12px;align-items:center;margin-top:10px}
.live{width:100%;background:#122134;aspect-ratio:5/3;border-radius:7px}.outText p{font-size:12px;color:var(--faint);margin-top:3px}.outText b{font-size:14px}
.verdict{display:flex;gap:5px;flex-wrap:wrap;align-items:center}.tape{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin-top:6px}
.tape button{padding:0;border-radius:3px;font-size:12px;min-height:25px;line-height:1}.tape button.post{background:#ede5f8;color:#6d418f}
.tape button.on{background:var(--ink);color:#fff}.tape button.arrived{border-bottom:3px solid var(--point)}.tape button.settled{outline:2px solid var(--mint)}
.captionLine{display:flex;align-items:center;justify-content:space-between;border-top:1px solid var(--line);padding-top:8px;margin-top:8px;font-size:12px;gap:8px;color:var(--faint)}
.clockFoot{margin-top:10px;display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:10px}
.clockFoot .summary{display:block;padding:12px 14px}.clockFoot .summary p{line-height:1.5;font-size:12px;margin-top:3px;color:#455c5f}
.stage{display:flex;justify-content:space-between;gap:14px;align-items:center}
.stage .row{gap:5px}.stage .row button{font-size:13px}
.mockFlag{color:#a23812;background:#fff0e8;padding:5px 10px;border-radius:7px;font-weight:650}
[hidden]{display:none!important}
@media(max-width:1060px){.clockFoot{grid-template-columns:1fr}.clockGrid{gap:8px}.twin{padding:12px}.cue{gap:5px}.cue b{font-size:12px}.outText b{font-size:13px}.resultRow{grid-template-columns:116px 1fr;gap:8px}.clockHeader h2{font-size:14px}.captionLine{font-size:11px}.methods button{gap:5px}.legend{gap:8px}.chooser{max-width:49%}}
@media(max-width:845px){.chooser{max-width:100%}.clockGrid{grid-template-columns:1fr}.methods button{flex-direction:column;line-height:1.2;padding:7px 0;min-height:44px}.methods{gap:5px}.legend{font-size:11px}.resultRow{grid-template-columns:134px 1fr}.cue{font-size:12px}.clockFoot{gap:6px}.ruler{margin-top:10px}.clockHeader h2{font-size:15px}.twin{padding:10px 12px}.stage{flex-wrap:wrap;gap:6px}}
@media(max-width:570px){.bar{margin-top:7px}.twin{padding:9px}.methods button{font-size:12px}.methods span{font-size:10px}.methods{gap:3px}.clockHeader{gap:4px}.clockHeader h2{font-size:13px}.cue{grid-template-columns:38px 1fr 1fr 1fr;font-size:11px;padding:3px}.cue img{width:38px}.cue b{font-size:11px}.outText p{font-size:11px}.outText b{font-size:12px}.ruler{margin:8px 9px 0 7px;height:99px}.ruler .epoch,.ruler .num{font-size:10px}.resultRow{grid-template-columns:100px minmax(0,1fr);gap:7px}.tape button{font-size:10px;min-height:22px}.settings{grid-template-columns:1fr 1fr .85fr}.legend{line-height:1.4;gap:4px 8px;padding-bottom:8px}.legend i{width:8px;height:8px}.stage .row button{font-size:12px}.clockHeader .tag{font-size:11px}.captionLine{flex-wrap:wrap;gap:2px}.clockFoot .summary{padding:10px}.shortcuts button{font-size:11px;padding-inline:3px}.top .row .brand{font-size:13px}}
@media(min-width:1060px) and (max-height:805px){
 .bar{margin:8px 0 6px}.context{padding:8px 14px;margin-bottom:7px}.methods{margin:6px 0}
 .methods button{min-height:34px}.ruler{height:99px;margin-top:6px}.legend{padding-bottom:7px}
 .twin{padding:9px 14px}.cue{line-height:1.28;padding:2px 4px}.captionLine{padding-top:5px;margin-top:5px}
 .resultRow{margin-top:6px}.clockFoot{margin-top:7px}.clockFoot .timeline{padding:8px 12px}
}
</style></head>
<body><header><div class="top"><div class="row"><span class="logo" aria-hidden="true"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M2 5l10 8 10-8M4 12l8 7 8-7"/></svg></span><strong class="brand">OpenSkydive</strong><span class="divider">/</span><strong>双时钟回放</strong><span class="tag">T1</span></div>
<div class="row"><small id="scope" class="compact">同画面 · 不同显示时标</small><button id="help">如何读图</button></div></div></header>
<main class="wrap">
<p id="mock" class="mockFlag" hidden>开发验证 · 模拟慢答，无正式得分</p>
<nav class="bar" aria-label="选择输入">
<div class="chooser row"><button id="prev" aria-label="上一句" class="arrow">‹</button><select id="which" aria-label="选择时间指代句"></select><button id="next" aria-label="下一句" class="arrow">›</button></div>
<div class="shortcuts"><small>跳到实例</small><button data-choice="success">两钟全对</button><button data-choice="failure">学习失利</button><button data-choice="simple">最近胜出</button><button data-choice="delay">晚绑定失利</button></div></nav>
<section class="box context"><div class="contextText"><small><b id="counter"></b><span id="kind"></span><b id="status" class="goal"></b></small><h1 id="words"></h1></div>
<div class="settings">
<select id="receipt" aria-label="文字收到时刻"><option value="2">第 2 格收到</option><option value="4">第 4 格收到</option></select>
<select id="order" aria-label="卡片亮起顺序"><option value="1">先左后右</option><option value="2">先右后左</option></select>
<select id="swap" aria-label="是否换位"><option value="0">不换位</option><option value="1">会换位</option></select>
</div></section>
<nav class="methods" aria-label="时间选择方式">
<button data-role="learned">学习选择<span></span></button><button data-role="nearest">直接最近<span></span></button>
<button data-role="uniform">均匀帧钟<span></span></button><button data-role="reply_time">误用回复<span></span></button>
</nav>
<div class="legend"><span><i class="l1"></i>亮起起点 · 事后标注</span><span><i class="l2"></i>保留帧</span><span><i class="l3"></i>提问前一秒</span><span><i class="l6"></i>显示帧</span><span id="replyMark"><i class="l4"></i>回复时间回推</span><span id="fakeMark"><i class="l5"></i>等距重建时刻</span><span id="methodTip"></span></div>
<div class="clockGrid" id="twins"></div>
<template id="twin">
<article class="box twin"><div class="clockHeader"><h2></h2><span class="tag truth"></span><span class="outcome"></span></div>
<div class="ruler" role="img"></div><div class="cueRows"></div>
<div class="resultRow"><img class="live" alt="实签命令重演画面"><div class="outText"><b class="terminal"></b><p class="actual"></p><p class="arrival"></p></div></div>
<div class="tape" aria-label="十六个签发格"></div><div class="captionLine"><span class="this"></span><span class="applied"></span></div>
</article></template>
<div class="clockFoot"><div class="box timeline">
<div class="stage"><strong id="stamp"></strong><div class="row"><button id="zero">从头</button><button id="text">到来信</button><button id="reply">到采纳</button><button id="finish">看结算</button></div></div>
<div class="transport"><div class="row"><button id="play" class="strong">播放</button><button class="arrow" aria-label="上一格" id="back">‹</button><button class="arrow" aria-label="下一格" id="forward">›</button></div><input type="range" id="scrub" aria-label="同步回放格号" min="0" max="16" step="1"><button id="numbers">核对数值</button></div>
</div>
<div class="summary box"><strong id="summary"></strong><p id="finding"></p></div></div>
<footer><span>完整文字收到时刻为 0 ms。两钟仅改变此前中间帧的显示时间。</span><span>命令每格 50 ms · 效果按合成环境时钟重演</span></footer>
<dialog id="modal"><div class="dialogTop spread"><h2 id="dialogTitle"></h2><button id="close">关闭</button></div><div id="body"></div></dialog>
</main><script type="application/json" id="payload">__CLOCK_DATA__</script>
<script>
'use strict';
const $=key=>document.getElementById(key),data=JSON.parse($("payload").textContent);
const labels={first:"首次",second:"次闪",time:"时间指代",hold:"按住",cancel:"撤销",unsure:"不确定"};
const names={learned:"学习选择",nearest:"直接最近",uniform:"均匀帧钟",reply_time:"误用回复"};
const terms=["首次","次闪"],side=["左","右"],titles=["时钟甲","时钟乙"],actions=["等","左移","右移","松手","取消"];
const notes={learned:"用保留时标与目标时间之差学习打分",nearest:"取两张中离查询点更近的一张",uniform:"只用首尾时间与帧号线性插值",reply_time:"从慢答可用的时刻回推一秒"};
let item,pair,role,index,timer=0,tick=0;
function show(key,value){$(key).textContent=value}
function create(parent,tag,style,value){const child=document.createElement(tag);child.className=style;child.textContent=value;parent.appendChild(child);return child}
function icon(img,i){if(img.dataset.index!==String(i)){img.src="data:image/png;base64,"+data.images[i];img.dataset.index=i}}
const signed=n=>(n>0?"+":"")+n+" ms";
const relative=t=>signed((t-pair.receipt)*50);
const ceiling=()=>15+pair.lag;
const origin=()=>pair.receipt*50;
function position(clock,j,policy){
 const a=clock.times[0],z=clock.times[23],i=clock.keep[j];
 return (policy==="uniform"?a+i*(z-a)/23:clock.times[i])-origin();
}
function query(method){return -1000+(method==="reply_time"?item.latency:0)}
function halt(){clearTimeout(timer);timer=0;show("play","播放")}
function move(t){halt();render(t)}
function animate(){if(timer){halt();return}if(tick===ceiling())render(0);show("play","暂停");function step(){timer=setTimeout(()=>{render(tick+1);if(tick<ceiling())step();else halt()},210)}step()}
function axis(host,c){
 const first=c.times[0]-origin(),percent=t=>100*(t-first)/(0-first);
 const add=(style,time,y,label="")=>{
   const z=create(host,"span",style,label);z.style.left=percent(time)+"%";
   if(y!==null)z.style.top=y+"px";return z;
 };
 host.setAttribute("aria-label","高亮起点分别为 "+c.onsets.map(i=>c.times[i]-origin()).join(" 与 ")+" 毫秒，查询为负一千毫秒");
 for(let i=0;i<c.times.length;i++){const t=c.times[i]-origin();add("tick",t,null).title="帧 "+i+" · "+signed(t)}
 add("refline",-1000,null);if(role==="reply_time")add("refline lateRef",query(role),null);
 for(let j=0;j<2;j++){
   const start=c.times[c.onsets[j]]-origin(),end=c.times[c.last[j]]-origin(),kept=position(c,j,"learned"),y=26+j*26;
   const band=add("eventBand",start,y);band.style.width=(percent(end)-percent(start))+"%";
   add("origin",start,y).title=terms[j]+"开始 "+signed(start);
   const title=add("num",start,y-12,terms[j]);title.style.left=Math.min(95,Math.max(5,percent(start)))+"%";
   const focused=c.run[role].routed===j;
   add("stored"+(focused?" selected":""),kept,y).title="缓存时刻 "+signed(kept);
   if(role==="uniform")add("stored estimated",position(c,j,role),y+9).title="重建时刻 "+position(c,j,role).toFixed(1)+" ms";
 }
 add("epoch",first,null,signed(first));add("epoch query",-1000,null,"−1,000 ms");create(host,"span","epoch zero","来信 0");
}
function card(c,n){
 const el=$("twin").content.firstElementChild.cloneNode(true),find=q=>el.querySelector(q);
 el.id="panel"+n;const run=c.run[role];
 find("h2").textContent=titles[n]+" · "+(run.routed<0?"未选":run.routed>1?["按住","撤销"][run.routed-2]:"选"+terms[run.routed]);
 find(".truth").textContent="应选"+terms[c.target]+" · 原"+side[c.sides[c.target]]+"卡";
 find(".outcome").textContent=run.ok?"按时成功":"未通过";find(".outcome").classList.add(run.ok?"good":"bad");
 axis(find(".ruler"),c);
 for(let j=0;j<2;j++){
  const line=create(find(".cueRows"),"div","cue"+(run.routed===j?" focus":""),"");
  const img=create(line,"img","","");img.alt="缓存 "+(j+1);icon(img,c.source[j]);
  const block=(caption,value)=>{const z=create(line,"div","",caption);create(z,"b","",value)};
  block(terms[j]+"起点",signed(c.times[c.onsets[j]]-origin()));
  block("缓存 "+(j+1)+" · "+side[c.predicted[j]],signed(position(c,j,"learned")));
  const value=position(c,j,role)-query(role);
  block("输入差值",signed(Number(value.toFixed(1))));
 }
 const state=run.held?"仍按住":run.cancelled?"取消拖动":run.mark===-1?"落在卡外":"放到原"+side[run.mark]+"卡";
 find(".terminal").textContent="结算 · "+state+(run.late?"（迟到）":"");
 find(".actual").textContent=run.signed===null?"未签发松手或取消":"签发 "+relative(run.signed)+" → 生效 "+relative(run.effect);
 find(".arrival").textContent=(run.available<0?"未及时采纳":"第 "+run.available+" 格采纳")+" · 命令延迟 "+pair.lag+" 格";
 const strip=find(".tape");
 for(let k=0;k<run.tape.length;k++){
   const value=Number(run.tape[k]),button=create(strip,"button",k===pair.receipt?"arrived":"","·←→放撤"[value]);
   button.title="格 "+k+" · "+relative(k)+" · "+actions[value];button.setAttribute("aria-label",button.title);button.onclick=()=>move(k);
   if(value>=3)button.classList.add("post");
 }
 $("twins").appendChild(el);
}
function render(t){
 tick=Math.min(ceiling(),Math.max(0,Math.round(t)));$("scrub").value=tick;
 show("stamp","格 "+tick+" · "+relative(tick));
 for(let n=0;n<2;n++){
  const panel=$("panel"+n),run=pair.twins[n].run[role],from=tick-pair.lag;
  icon(panel.querySelector(".live"),run.frames[tick]);
  panel.querySelectorAll(".tape button").forEach((el,i)=>{
    el.classList.toggle("on",i===tick);el.classList.toggle("settled",i===from&&run.tape[i]!=="0");
  });
  panel.querySelector(".this").textContent=tick<16?"签发  "+actions[run.tape[tick]]:"签发已截止";
  panel.querySelector(".applied").textContent="生效  "+(from>=0&&run.tape[from]!=="0"?actions[run.tape[from]]+"（格 "+from+" 签发）":"无");
 }
}
function choose(i,j,method){
 halt();item=data.items[i];index=i;pair=item.pairs[j];role=method;$("which").value=i;
 $("prev").disabled=i===0;$("next").disabled=i===data.items.length-1;
 $("receipt").value=pair.receipt;$("order").value=pair.history;$("swap").value=Number(pair.swap);
 const states=pair.twins.map(z=>z.run[role]),win=states.every(z=>z.ok);
 show("counter","时间句 "+(i+1)+" / "+data.items.length);
 show("kind",(data.mock?"模拟慢答":"Qwen")+" · "+labels[item.pred]+" · "+item.latency.toFixed(2)+" ms 可用");
 show("status",win?"两钟均成功":"未能两钟全对");
 show("words","“"+item.text+"”");show("methodTip",notes[role]);
 $("replyMark").hidden=role!=="reply_time";$("fakeMark").hidden=role!=="uniform";
 for(const btn of document.querySelectorAll("[data-role]")){
  const m=btn.dataset.role;btn.setAttribute("aria-pressed",String(role===m));
  btn.querySelector("span").textContent=data.mock?"开发":data.totals[m]+" / "+data.items.length*8+" 对";
 }
 for(const btn of document.querySelectorAll("[data-choice]")){
  const match=data.picks[btn.dataset.choice];btn.hidden=!match;
  btn.setAttribute("aria-pressed",String(!!match&&match[0]===i&&match[1]===j&&match[2]===role));
 }
 $("twins").replaceChildren();pair.twins.forEach(card);
 $("scrub").max=ceiling();
 const admitted=states[0].available,deadline=relative(16);
 show("summary",(pair.swap?"第 "+pair.flip+" 格两卡换位":"两卡不换位")+" · 第 "+pair.permit+" 格允许松手 · 截止 "+deadline);
 let tip="画面和缓存帧号相同，仅显示时标改变。圆点是事后标注，方块才是模型保存的时间。";
 if(item.pred!=="time"||admitted<0)tip="本句没有激活选时。显示的时间差只供事后诊断，实际动作按慢答是否被采纳及其类别推进。";
 else if(role==="uniform")tip="两钟的首尾和帧序一致。均匀插值给两钟同一个选择，无法同时选对相反目标。";
 else if(role==="reply_time")tip="从慢答可用时刻回推，查询变为 "+signed(Number(query(role).toFixed(1)))+"。红色原查询线仍用于裁判。";
 else if(!win&&states.every((z,k)=>z.selection===pair.twins[k].target))tip="两钟的事件序号都选对了，请继续核查方向读出、换位、命令生效和截止。";
 else if(!win)tip="至少一钟的选择与起点判据不一致。对照保留帧与实际高亮开始的时差。";
 show("finding",tip);
 render(Math.max(16,...states.map(z=>z.effect||0)));
}
function option(){
 const a=Number($("order").value),b=Number($("receipt").value),c=Boolean(Number($("swap").value));
 choose(index,item.pairs.findIndex(p=>p.history===a&&p.receipt===b&&p.swap===c),role);
}
function switchTo(i){choose(i,item.pairs.indexOf(pair),role)}
function inspect(help){
 halt();const body=$("body");body.replaceChildren();
 const p=value=>create(body,"p","",value),title=value=>create(body,"h3","",value);
 function table(headers,values){
  const box=create(body,"div","tableWrap",""),tab=create(box,"table","","");
  for(const [i,row] of [headers,...values].entries()){
   const tr=create(tab,"tr","","");for(const value of row)create(tr,i?"td":"th","",value);
  }
 }
 show("dialogTitle",help?"如何比较两种时钟":"逐项核对");
 if(help){
  title("在同一段过去里，用户指的是哪一次");
  p("最初已拖动副本，目的地是第一次亮起的卡片。用户在第 2 或第 4 格送达一整句文字，改为指定来信前约一秒刚开始亮起的卡片。没有音频输入。");
  p("每个例子有两套时钟。两套的 24 张图、帧序、起止时间、选中帧号、控制初态和物理约束完全相同。只有中间帧的显示时间不同。原始画面相同是指发出后续动作前。不同的动作会导致不同屏幕。");
  title("两条时间带");
  p("细线表示显示帧，圆点标记高亮开始，浅绿色短带从第一次亮到最后一次亮的可见样本。起点取真实首帧，仅供离线标注。方块表示缓存槽的真实时间。若起点与缓存重合，圆点和方块会叠在一起。两行分别对应第一次和第二次事件，缓存按时间先后放入两行。");
  p("离红线最近的起点确定答案。输入差值为相应槽的时刻减该方法使用的查询时刻。均匀帧钟的紫菱形表示按首尾重建的缓存时刻。误用回复时的紫虚线把查询按慢答的实测延迟平移。");
  title("动作与判分");
  p("红色下沿是收信格，圆点按钮表示等，左右箭头是移动，放与撤为松手和取消。点击按钮逐格核对。深色为当前签发格，绿色描边标出本格生效的旧命令。控制从 0 开始，第 16 格为截止，之后排空旧队列。");
  p("双钟都要在截止前或恰好截止时完成放置。页首每法的数字按 48 句 × 2 方向顺序 × 2 收信格 × 2 换位条件计 384 对。这里只展示时间指代题，另有不涉时间和歧义的控制题。");
  p("跳转按实测次序、先左后右优先、第 2 格优先、不换位优先，取第一个符合项。学习成功和失利按配对判定。最近胜出要求直接最近成功且学习失败。晚绑定失利要求学习成功且误用回复失败。没有对应记录的按钮会隐藏。");
  title("能说明什么");
  p("双钟的高亮中点分别严格早于 −900 ms 和晚于 −800 ms，以开始拖动的分叉时刻为基准。第 2、4 格的答案因此相同。能区别两套时标，不足以证明会随用户的开口时刻改变选择，或能理解任意时间跨度。");
 }else{
  title("时间与候选");
  p("表内毫秒均相对文字收到时刻。缓存属于哪次事件仅供核查。这里没有把事件起点交给策略。");
  const rows=[];
  for(let k=0;k<2;k++){
   const c=pair.twins[k];
   for(let j=0;j<2;j++){
    const frame=c.keep[j],event=c.onsets.findIndex((s,u)=>frame>=s&&frame<=c.last[u]);
    rows.push([titles[k]+" · "+terms[j],c.onsets[j],c.times[c.onsets[j]]-origin(),frame,c.times[frame]-origin(),event<0?"无":terms[event],position(c,j,role).toFixed(1)]);
   }
  }
  table(["事件","首帧","起点","存帧","时标","归属","方法输入"],rows);
  p("裁判查询 −1,000 ms。选时方法的查询 "+query(role).toFixed(2)+" ms。显示时钟按合成环境指定，Qwen 可用时间为主机测量。实际签发序列来自记录，以下签发格和生效格按仿真时钟计。");
  title("逐方法核对");
  table(["方法","时钟甲","时钟乙","配对"],Object.keys(names).map(m=>{
   const both=pair.twins.map(c=>c.run[m]);
   return [names[m],...both.map(y=>y.routed<0?"未路由":y.routed<2?terms[y.routed]:["按住","撤销"][y.routed-2]),both.every(y=>y.ok)?"通过":"失败"];
  }));
  title("每个原始样本的显示时刻");
  table(["帧号","时钟甲","时钟乙"],Array.from({length:24},(_,j)=>[j,...pair.twins.map(c=>c.times[j]-origin())]));
  p("实签表 SHA-256 "+data.source);
 }
 $("modal").showModal();$("modal").scrollTop=0;
}
$("mock").hidden=!data.mock;
for(const [i,row] of data.items.entries()){
 const o=create($("which"),"option","",String(i+1).padStart(2,"0")+"  "+row.text);o.value=i;
}
for(const b of document.querySelectorAll("[data-role]"))b.onclick=()=>choose(index,item.pairs.indexOf(pair),b.dataset.role);
for(const b of document.querySelectorAll("[data-choice]"))b.onclick=()=>choose(...data.picks[b.dataset.choice]);
for(const k of ["swap","receipt","order"])$(k).onchange=option;
$("which").onchange=()=>switchTo(Number($("which").value));$("prev").onclick=()=>switchTo(index-1);$("next").onclick=()=>switchTo(index+1);
$("scrub").oninput=()=>move(Number($("scrub").value));$("zero").onclick=()=>move(0);$("finish").onclick=()=>move(ceiling());
$("text").onclick=()=>move(pair.receipt);$("reply").onclick=()=>{const n=pair.twins[0].run[role].available;move(n<0?ceiling():n)};
$("back").onclick=()=>move(tick-1);$("forward").onclick=()=>move(tick+1);$("play").onclick=animate;
$("help").onclick=()=>inspect(true);$("numbers").onclick=()=>inspect(false);$("close").onclick=()=>$("modal").close();
document.addEventListener("keydown",ev=>{
 if($("modal").open||ev.ctrlKey||ev.metaKey||ev.altKey||/SELECT|INPUT|TEXTAREA/.test(ev.target.tagName))return;
 if(ev.key===" "&&ev.target.tagName==="BUTTON")return;
 const controls={ArrowLeft:()=>move(tick-1),ArrowRight:()=>move(tick+1),Home:()=>move(0),End:()=>move(ceiling())," ":animate};
 if(Object.hasOwn(controls,ev.key)){ev.preventDefault();controls[ev.key]()}
});
choose(...(data.picks.success||[0,0,"learned"]));
</script></body></html>'''
