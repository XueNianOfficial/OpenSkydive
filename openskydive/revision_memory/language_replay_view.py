"""Single-file offline reader layout. The builder substitutes escaped, audited JSON only."""
HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>一句改口，两条路径 · OpenSkydive</title>
<style>
:root{--text:#152528;--faint:#59696b;--line:#dde3e3;--paper:#fff;--mint:#006759;--wash:#e6f5ef;--red:#a03a23;--grey:#edf1f3;--base:#f4f6f4}
*{box-sizing:border-box}html{font:14px/1.45 system-ui,'Segoe UI','Microsoft YaHei',sans-serif;background:var(--base);color:var(--text);font-variant-numeric:tabular-nums}
body,h1,h2,h3,p,figure,dl,dd{margin:0}h1{font-size:22px;line-height:1.4;font-weight:650}h2{font-size:15px}h3{font-size:13px}small{font-size:12px;color:var(--faint)}
button,input,select{font:inherit;color:inherit}button,select{border:1px solid var(--line);border-radius:8px;background:white;cursor:pointer;min-height:32px;padding:4px 10px;white-space:nowrap}
button:hover,select:hover{border-color:#8da4a2;background:#f5fbfa}button:disabled{opacity:.4;cursor:default}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #48a9a5;outline-offset:2px}
button:active{transform:translateY(1px)}button[aria-pressed=true],.strong,.strong:hover{background:var(--text);border-color:var(--text);color:#fff}
input[type=range]{min-width:0;width:100%;accent-color:var(--mint);cursor:pointer;margin:0}
.row,.spread,.title,.settings,.bar,.context,.shortcuts,.top,.pair,.each,.marks{display:flex;align-items:center;gap:8px;min-width:0}
.spread,.each,.bar,.context,.top{justify-content:space-between}.wrap{max-width:1290px;padding:0 22px 18px;margin:auto}
header{border-bottom:1px solid var(--line);background:var(--paper)}.top{height:50px;max-width:1290px;padding:0 22px;margin:auto}
.logo{display:grid;place-items:center;width:26px;height:26px;background:#152528;border-radius:7px;color:#8cf2d7}
.brand{font-size:16px;letter-spacing:-.55px}.divider{color:#adb8b8;margin:0 4px}.muted,dt,.note{color:var(--faint)}
.tag,.outcome{border-radius:6px;font-size:12px;white-space:nowrap;padding:3px 7px;background:var(--grey);font-weight:600}
.good{background:var(--wash);color:var(--mint)}.bad{background:#fff0e8;color:var(--red)}
.bar{margin:14px 0 10px}.chooser{flex:1;max-width:54%;gap:5px}.chooser select{flex:1;min-width:0;max-width:100%;text-overflow:ellipsis}
.arrow{font:18px/1 system-ui;width:32px;padding:0}.shortcuts,.settings{gap:6px}.shortcuts button{font-size:13px}
.box{border:1px solid var(--line);border-radius:14px;background:var(--paper);min-width:0}
.context{padding:14px 17px;margin-bottom:12px;gap:18px}.contextText{min-width:0;display:grid;gap:4px}
.contextText small{display:flex;flex-wrap:wrap;align-items:center;gap:7px}.settings{flex-wrap:wrap;justify-content:end;max-width:415px;flex-shrink:0}
.settings select{font-size:13px;padding-left:6px}.goal{color:var(--mint);font-weight:600}.board{display:grid;grid-template-columns:minmax(0,1fr) 326px;gap:12px;align-items:start}
.stack{display:grid;gap:10px;min-width:0}.duo{display:grid;gap:10px;grid-template-columns:repeat(2,minmax(0,1fr))}
.lane{padding:12px 14px 10px}.lane.b{border-color:#a0c4ba}.lane .title{min-height:30px}.pill{background:#e9edf2;color:#344760;font-weight:750;font-size:12px;line-height:24px;padding:0 7px;border-radius:6px}
.b .pill{background:var(--wash);color:var(--mint)}.lane select{font-weight:650;border-color:transparent;padding:0;color:var(--mint);background-color:transparent;max-width:130px;min-height:27px}
.screen{background:#0e1b29;border-radius:9px;display:grid;place-items:center;height:clamp(151px,24vh,234px);margin:9px 0 8px;overflow:hidden}
img{display:block;image-rendering:pixelated}.screen img{height:100%;max-width:100%;min-height:0;object-fit:contain;aspect-ratio:5/3}
.lane dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:5px 12px;font-size:13px;line-height:1.5}
.lane dd{text-align:right;font-weight:550;overflow-wrap:anywhere}.lane dd.now{color:var(--mint);font-weight:700}.lane dt{white-space:nowrap}
.lane .final{margin-top:9px;padding-top:8px;border-top:1px solid var(--line);font-size:12px;line-height:1.4;min-height:26px}
.readout{padding:14px 16px}.readout h2{letter-spacing:.3px}.readout .each{gap:6px;margin-top:7px;line-height:1.45;font-size:13px}
.readout p{font-size:12px;color:var(--faint);line-height:1.55;margin-top:7px}.readout b{text-align:right}
.readout .caption{text-transform:uppercase;letter-spacing:1px;font-size:11px;font-weight:700;color:var(--mint)}
.hotline{height:5px;overflow:hidden;background:var(--grey);border-radius:4px;margin:8px 0 2px}.hotline span{background:#008d77;height:100%;display:block}
.cut{height:1px;background:var(--line);margin:12px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:7px}
.pair figure{display:flex;align-items:center;gap:7px;flex-wrap:wrap}.pair img{width:69px;border-radius:5px;background:#132336}.pair figcaption{font-size:12px;line-height:1.4;color:var(--faint)}
.pair figcaption b{display:block;color:var(--text);text-align:left}.details{width:100%;margin-top:12px}
.timeline{padding:11px 14px;display:grid;gap:6px}.timeline strong{font-size:16px;white-space:nowrap}
.marks{position:relative;height:13px;margin:0 8px}.marks i{position:absolute;transform:translateX(-50%);color:var(--faint);font:11px/1.2 system-ui;white-space:nowrap}
.marks i.em{color:var(--mint);font-weight:650}.marks i::before{content:'';display:block;margin:-2px auto 1px;width:1px;height:4px;background:currentColor}
.transport{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:10px}.transport button{min-height:31px}.transport .row{gap:4px}
.transport select{max-width:84px;padding:4px 2px}.summary{padding:11px 14px;font-size:13px;background:#edeff0;border:0;line-height:1.55;display:flex;align-items:center;gap:10px}
.summary strong{color:var(--mint)}.summary span{min-width:0}.summary button{flex:none}
footer{display:flex;justify-content:space-between;gap:12px;color:var(--faint);font-size:12px;padding:12px 2px 0}
dialog{width:min(720px,94vw);max-height:88vh;overflow:auto;border:1px solid #c8d3d2;border-radius:17px;padding:0;color:var(--text)}
dialog::backdrop{background:#08171888}.dialogTop{position:sticky;top:0;background:#fff;padding:14px 18px;border-bottom:1px solid var(--line);z-index:1}
#body{padding:5px 18px 19px;overflow-wrap:anywhere;line-height:1.6}#body h3{margin:14px 0 5px;font-size:14px}#body p{margin:5px 0;color:#445456;font-size:13px}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin:5px 0 10px}th,td{padding:4px 6px;border-bottom:1px solid var(--line);font-weight:500;text-align:right}
th{background:var(--base)}th:first-child,td:first-child{text-align:left}.tableWrap{overflow-x:auto}
@media(max-width:1050px){.board{grid-template-columns:minmax(0,1fr) 286px}.wrap,.top{padding-left:12px;padding-right:12px}.shortcuts small,.wide{display:none}.context{flex-direction:column;align-items:stretch;gap:8px}.settings{max-width:none;justify-content:start}.lane{padding:10px}.pair img{width:61px}.screen{height:auto;aspect-ratio:5/3}.lane .title{gap:4px}.title h2,.lane select{font-size:13px}}
@media(max-width:845px){.board{grid-template-columns:1fr}.bar{flex-wrap:wrap}.chooser{max-width:100%;flex-basis:100%}.shortcuts{width:100%}.shortcuts button{flex:1;padding:3px 5px}.readout{padding:13px}.readout .pair img{width:80px}.settings select{flex:auto}.top{height:48px}.summary{background:#e7efed}footer{flex-wrap:wrap;gap:4px}.brand{font-size:15px}h1{font-size:19px}.lane .final{min-height:34px}.timeline{padding:10px 12px}.stack{gap:9px}}
@media(max-width:570px){html{font-size:13px}.wrap,.top{padding-left:9px;padding-right:9px}.compact,.top .tag,.plus{display:none}.brand{font-size:14px}.divider{margin:0}.top .row{gap:6px}.top button{font-size:12px;padding:3px 7px}.chooser{max-width:100%}.chooser select{width:80%}.bar{margin:9px 0 8px}.shortcuts button,.settings select{font-size:12px}.shortcuts,.settings{gap:4px}.context{padding:10px;margin-bottom:8px}h1{font-size:17px}.contextText small{font-size:11px;gap:5px}.settings{display:grid;grid-template-columns:1fr 1.04fr .91fr}.settings select{width:100%;padding:3px 1px;min-width:0}.board,.stack,.duo{gap:6px}.lane{padding:7px 7px 8px}.box{border-radius:10px}.lane .title{min-height:24px}.lane select{min-height:24px;font-size:12px;max-width:78px}.title h2{font-size:12px}.pill{display:none}.outcome{font-size:11px;padding:2px 4px}.lane .spread{gap:2px}.screen{margin:6px 0;border-radius:5px}.lane dl{font-size:11px;gap:4px 5px;line-height:1.4}.lane dt{color:#566667}.lane .final{font-size:11px;min-height:36px;padding-top:5px;margin-top:6px}.timeline{padding:8px 10px 11px}.transport{gap:4px}.transport button{padding:3px 6px}.transport select{max-width:58px;font-size:12px}.timeline strong{font-size:14px}.timeline .row{gap:3px}.timeline .spread small{font-size:11px}.summary{font-size:12px;padding:8px;gap:5px}.summary button{padding:3px 6px;font-size:12px}.marks i{font-size:10px}.readout{padding:10px 12px}.readout .pair img{width:67px}.readout .each{font-size:12px}.dialogTop,#body{padding-left:12px;padding-right:12px}.tableWrap table{font-size:11px}.tableWrap th,.tableWrap td{padding:4px 3px}footer{font-size:11px}}
@media(max-width:570px){.settings{gap:6px}.bar{gap:7px}.lane dl{row-gap:6px}.lane dd{font-size:11px}.shortcuts{gap:5px}.marks i{font-size:9px}.marks i:first-child{margin-left:-4px}.marks i:nth-child(2){margin-left:4px}.timeline{padding-bottom:12px}.timeline .spread .row button{padding-inline:7px}}
</style></head>
<body>
<header><div class="top"><div class="row"><span class="logo" aria-hidden="true"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M2 5l10 8 10-8M4 12l8 7 8-7"/></svg></span><strong class="brand">OpenSkydive</strong><span class="divider">/</span><strong>改口回放</strong><span class="tag">L3</span></div>
<div class="row"><small class="compact">96 句合成中文 · 离线双路对照</small><button id="info">如何读图</button></div></div></header>
<main class="wrap">
<nav class="bar" aria-label="选择实测输入">
<div class="row chooser"><button id="prevCase" class="arrow" aria-label="上一句">‹</button><select id="which" aria-label="选择一句中文"></select><button id="nextCase" class="arrow" aria-label="下一句">›</button></div>
<div class="shortcuts"><small>跳到实例</small><button data-pick="rescue">抢回时间</button><button data-pick="loss">提前移动失利</button><button data-pick="twice">句内改口</button><button data-pick="unclear">歧义风险</button></div>
</nav>
<section class="box context">
<div class="contextText"><small><b id="serial"></b> · 完整文字一次到达 <span id="category"></span><b class="goal" id="truth"></b></small><h1 id="message"></h1></div>
<div class="settings">
<select id="receipt" aria-label="文字何时到达"><option value="4">第 4 格收到</option><option value="2">第 2 格收到</option></select>
<select id="order" aria-label="卡片亮起顺序"><option value="1">先左后右</option><option value="2">先右后左</option></select>
<select id="swap" aria-label="是否换位"><option value="0">不换位</option><option value="1">会换位</option></select></div>
</section>
<div class="board"><div class="stack">
<div class="duo">
<section class="box lane" id="left">
<div class="spread"><div class="title"><span class="pill">A</span><h2>等待慢答</h2></div><span class="outcome"></span></div>
<div class="screen"><img alt="等待慢答的实签动作重建画面"></div>
<dl><dt>本格签发</dt><dd class="now"></dd><dt>在途<span class="compact">命令</span></dt><dd class="queue"></dd><dt>刚生效</dt><dd class="effect"></dd></dl>
<p class="final"></p>
</section>
<section class="box lane b" id="right">
<div class="spread"><div class="title"><span class="pill">B</span><select id="role" aria-label="右侧对照方法"><option value="learned">快速预测</option><option value="rule">规则预移</option></select></div><span class="outcome"></span></div>
<div class="screen"><img alt="预移动策略的实签动作重建画面"></div>
<dl><dt>本格签发</dt><dd class="now"></dd><dt>在途<span class="compact">命令</span></dt><dd class="queue"></dd><dt>刚生效</dt><dd class="effect"></dd></dl>
<p class="final"></p>
</section>
</div>
<section class="box timeline">
<div class="spread"><strong id="stamp"></strong><small id="phase"></small></div>
<div class="transport"><div class="row"><button id="play" class="strong">播放</button><button id="back" aria-label="上一格" class="arrow">‹</button><button id="next" aria-label="下一格" class="arrow">›</button></div>
<div><input type="range" id="scrub" aria-label="拖动回放时间线" min="0" max="16" step="1" value="0"><div id="marks" class="marks" aria-hidden="true"></div></div>
<select id="speed" aria-label="播放速度"><option value=".125">⅛ 速</option><option value=".25" selected>¼ 速</option><option value=".5">½ 速</option><option value="1">原速</option></select></div>
<div class="spread"><div class="row"><button id="home">从头</button><button id="atText">到来信</button><button id="atSlow">到采纳</button><button id="end">看结算</button></div><small class="wide">← → 单格 · 空格播放</small></div>
</section>
<div class="summary box"><span id="insight"></span><button id="audit">本格明细</button></div>
</div>
<aside class="readout box">
<div class="spread"><h2>同一句话的两次判断</h2><span class="caption">实测</span></div>
<div class="each"><span id="fastLabel">快速预测</span><b id="fast"></b></div>
<div class="hotline"><span id="strength"></span></div><p id="confidence"></p>
<div class="each"><span>Qwen3.5-4B</span><b id="model"></b></div><p id="reply"></p>
<div class="cut"></div>
<div class="spread"><h2>收到文字前的记忆</h2><small>已有拖动</small></div>
<div class="pair">
<figure><img id="cue0" alt="第一张缓存原图"><figcaption><b id="first"></b><span id="time0"></span></figcaption></figure>
<figure><img id="cue1" alt="第二张缓存原图"><figcaption><b id="second"></b><span id="time1"></span></figcaption></figure>
</div>
<p id="history"></p>
<div class="cut"></div>
<div class="each"><b>8 种情形全成功的句数</b><small>80 句可判题</small></div>
<div class="each"><span>等待慢答</span><b id="totalA"></b></div><div class="each"><span id="totalLabel"></span><b id="totalB"></b></div>
<p>另 16 句歧义只记风险。两路共享一次慢答。提前阶段仅允许移动，松手和取消须等慢答。</p>
<button class="details" id="modelData">查看原始分数与细步时间</button>
</aside></div>
<footer><span>合成桌面 · 80 × 48 原始像素 · 按已签发命令重建，50 ms 一格。</span><span>收信为零点。屏幕效果遵循环境时钟，模型与派发时间来自测量。</span></footer>
<dialog id="modal"><div class="dialogTop spread"><h2 id="dialogTitle"></h2><button id="close">关闭</button></div><div id="body"></div></dialog>
</main>
<script type="application/json" id="payload">__L3_DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById("payload").textContent);
const $=id=>document.getElementById(id), txt=(id,x)=>$(id).textContent=x;
const group={direct:"直接说",contrast:"对照纠正",embedded:"引语与旁话",twice:"句内两次改口",ambiguous:"语义不明"};
const meanings={first:"第一个",second:"第二个",hold:"按住不放",cancel:"取消拖动",keep:"按原计划",unsure:"无法判断"};
const verbs=["等","左移","右移","松手","取消"], previews=["首次","次闪","暂缓移动"];
const names={wait:"等待慢答",rule:"规则预移",learned:"快速预测"};
const keys=Object.keys(meanings), ms=n=>(n/1e6).toFixed(2)+" ms", pct=p=>(p*100).toFixed(2)+"%";
function rel(t){const n=(t-branch.receipt)*data.tick;return (n>0?"+":"")+n+" ms"}
function draw(img,k){if(img.dataset.key!==String(k)){img.src="data:image/png;base64,"+data.images[k];img.dataset.key=k}}
let item,branch,tick=0,role="learned",timer=0;
const limit=()=>branch.lanes.wait.frames.length-1;
function stop(){clearTimeout(timer);timer=0;txt("play","播放")}
function toggle(){if(timer){stop();return}if(tick===limit())seek(0);txt("play","暂停");function advance(){timer=setTimeout(()=>{seek(tick+1);if(tick<limit())advance();else stop()},data.tick/Number($("speed").value))}advance()}
function move(t){stop();seek(t)}
function outcome(state){
 if(state.held)return "仍按住";
 if(state.cancelled)return "已撤销";
 if(state.delivered===-1)return "落在卡片外";
 return "放到原"+(state.delivered===0?"左卡":"右卡");
}
function displayLane(id,lane){
 const r=$(id),get=key=>r.querySelector("."+key),s=lane.state,act=lane.actions;
 draw(r.querySelector("img"),lane.frames[tick]);
 get("outcome").textContent=s.ok===null?"只看风险":s.ok?"最终成功":"最终失败";
 get("outcome").className="outcome "+(s.ok===null?"":s.ok?"good":"bad");
 get("now").textContent=tick<data.steps?verbs[act[tick]]:"已截止";
 const queue=[];for(let k=Math.max(0,tick-branch.lag+1);k<=Math.min(tick,data.steps-1);k++){
   if(act[k])queue.push(verbs[act[k]]+"·"+(k+branch.lag-tick));
 }
 get("queue").textContent=queue.join("  ")||"无";
 const from=tick-branch.lag;
 get("effect").textContent=from>=0&&act[from]?verbs[act[from]]+"（格 "+from+"）":"无";
 const finish=s.effect===null?"":(" · "+rel(s.effect));
 get("final").textContent="结算  "+outcome(s)+finish+(s.late?" · 超时":"");
}
function seek(t){
 tick=Math.max(0,Math.min(limit(),Math.round(t)));$("scrub").value=tick;
 displayLane("left",branch.lanes.wait);displayLane("right",branch.lanes[role]);
 txt("stamp","格 "+tick+"  ·  "+rel(tick));
 const phase=tick<branch.receipt?"仍在执行原要求":tick<branch.apply?"已收文字，慢答在途":tick<data.steps?"已采纳慢答":"截止后排空命令";
 txt("phase",phase);
 const a=branch.lanes.wait,b=branch.lanes[role],forward=tick<data.steps;
 let story;
 if(!forward)story="不再签发。到第 16 格仍可准时生效，之后才生效的松手会被记为迟到。";
 else if(tick<branch.receipt)story="两路都按最初要求拖向第一次亮起的卡片，还看不到新文字。";
 else if(tick<branch.apply){
  const wait=verbs[a.actions[tick]],fast=verbs[b.actions[tick]];
  story=wait===fast?"慢答仍在计算，本格两路都等待。之前签发的移动仍会生效。":"左路等待，右路"+fast+"。此次移动将在第 "+(tick+branch.lag)+" 格生效。";
 }else if(item.pred==="unsure")story="慢答判为无法确定，此后两路都不再下发移动、松手或取消。";
 else if(a.actions[tick]!==b.actions[tick])story="两路已采纳同一慢答。此前签发的命令和屏上位置有差异，本格动作不同。";
 else story="两路已采纳同一慢答。已签发的命令仍按顺序生效，终态另按截止时刻判定。";
 txt("insight",story);
}
function highlight(){
 for(const el of document.querySelectorAll("[data-pick]")){
  const [i,j]=data.shortcuts[el.dataset.pick];
  el.setAttribute("aria-pressed",i===item.rank&&item.branches[j]===branch&&role==="learned"?"true":"false");
 }
}
function choose(i,j=0,kind=role){
 stop();role=kind;item=data.items[i];branch=item.branches[j];$("which").value=i;$("role").value=role;
 $("receipt").value=branch.receipt;$("swap").value=Number(branch.swap);$("order").value=branch.order;
 $("prevCase").disabled=i===0;$("nextCase").disabled=i===data.items.length-1;
 txt("serial",String(i+1).padStart(2,"0")+" / 96");txt("category",group[item.style]);txt("message","“"+item.text+"”");
 txt("truth",item.truth?"参考意图 · "+meanings[item.truth]:"无唯一参考答案");
 const rule=role==="rule",choice=rule?item.rule:item.choice;
 const target=choice===2?"":((Number(branch.read[choice][1]>branch.read[choice][0])^Number(branch.swap&&branch.flip<=branch.receipt))?" → 右":" → 左");
 txt("fastLabel",names[role]+" · "+previews[choice]+target);txt("fast",ms(rule?item.ruleNs:item.fast));
 let risk=item.scores[2]+item.scores[3]+item.scores[5],pf=item.scores[0]+item.scores[4],ps=item.scores[1];
 $("strength").parentElement.hidden=rule;
 $("strength").style.width=(100*Math.max(pf,ps)).toFixed(2)+"%";
 txt("confidence",rule?"手写规则无概率输出。只允许预先左右移动。":"首次或照旧 "+pct(pf)+" · 次闪 "+pct(ps)+" · 暂停、撤销或不明 "+pct(risk));
 txt("model",ms(item.slow[2]));
 txt("reply","原始词元 "+item.raw+" · "+meanings[item.pred]+"，第 "+branch.apply+" 格开始采纳。");
 for(let k=0;k<2;k++){
   draw($("cue"+k),branch.cache[k]);
   txt(k?"second":"first",(k?"次闪":"首次")+" · "+(branch.read[k][0]>=branch.read[k][1]?"左":"右"));
   txt("time"+k,(branch.stamps[k]-branch.receipt*data.tick)+" ms");
 }
 txt("history","最初要放到首次亮起的卡片。"+(branch.swap?"第 "+branch.flip+" 格两卡换位。":"两卡保持原位。")+"命令延迟 "+branch.lag+" 格生效。");
 txt("totalLabel",names[role]);txt("totalA",data.totals.wait[0]+" / 80");txt("totalB",data.totals[role][0]+" / 80");
 $("scrub").max=limit();$("marks").replaceChildren();
 for(const [k,s] of [[branch.receipt,"来信"],[branch.apply,"采纳"],[16,"截止"]]){
  const mark=document.createElement("i");mark.style.left=(k*100/limit())+"%";mark.textContent=s;
  if(k===branch.receipt)mark.className="em";$("marks").appendChild(mark);
 }
 highlight();
 const p=branch.lanes.wait.frames.findIndex((v,k)=>v!==branch.lanes[role].frames[k]);
 seek(p<0?branch.receipt:p);
}
function adjust(){
 const r=Number($("receipt").value),h=Number($("order").value),x=Boolean(Number($("swap").value));
 choose(item.rank,item.branches.findIndex(b=>b.receipt===r&&b.order===h&&b.swap===x),$("role").value);
}
function jump(i){choose(i,item.branches.indexOf(branch))}
function node(name,value,host=$("body")){
 const n=document.createElement(name);n.textContent=value;host.appendChild(n);return n;
}
function para(v){node("p",v)}function head(v){node("h3",v)}
function table(headers,content){
 const box=node("div","");box.className="tableWrap";const tab=node("table","",box);
 for(const [j,values] of [headers,...content].entries()){
  const row=node("tr","",tab);for(const value of values)node(j===0?"th":"td",value,row)
 }
}
function inspect(mode){
 stop();$("body").replaceChildren();
 const terms=keys.map(k=>meanings[k]),a=branch.lanes.wait,b=branch.lanes[role],lab=names[role];
 function stepInfo(){
  head("第 "+tick+" 格 · 来信 "+rel(tick));
  const signed=tick-branch.lag;
  if(tick<data.steps){
   const [edge,start,sent,end]=branch.times[tick];
   table(["相对来信","时间"],[["控制采样边界",ms(edge)],["本批进入",ms(start)],["本批签发",ms(sent)],["推进完成",ms(end)]]);
   para("本批进入至签发 "+ms(sent-start)+"，环境推进 "+ms(end-sent)+"。同一到达时刻的 24 条物理轨迹合批计时，包含读图、控制、保护和派发准备。");
   table(["策略","原提议","保护后","实签"],[a,b].map((v,k)=>[k?lab:"等待慢答",verbs[v.proposals[tick]],verbs[v.guard[tick]],verbs[v.actions[tick]]]));
  }else para("控制器已到截止时刻。此格只回放队列中已签发的效果。");
  if(signed>=0){
   para("第 "+signed+" 格签发的命令在本格生效。左路"+verbs[a.actions[signed]]+"，右路"+verbs[b.actions[signed]]+"。这里用仿真时钟结算效果。");
  }
  if(tick<data.steps){
    for(const [k,run] of [a,b].entries()){
      const scores=data.states[run.motors[tick]];head((k?lab:"等待慢答")+" · 控制器动作分数");
      table(["意图",...verbs],["原左卡","原右卡","按住","取消"].map((v,j)=>[v,...scores.slice(j*5,j*5+5).map(n=>n.toFixed(4))]));
    }
  }
 }
 function scoreInfo(){
   head("本句的两次判断");
   para("Qwen 全词表首词元为 "+item.raw+"，编号 "+item.token+"。可选 A 至 F 的最高分对应“"+meanings[item.pred]+"”。输入 "+item.length+" 个词元。");
   table(["类别","平均概率","Qwen 原始分数"],terms.map((name,j)=>["ABCDEF"[j]+" · "+name,pct(item.scores[j]),item.logits[j].toFixed(4)]));
   para("三套字符模型的概率取平均。首次与照旧相加，或次闪单项，至少达到 90%，且按住、取消与不明合计不高于 3%，才准许提前移动。未过门限时暂缓。这些数值来自模型分布，未做概率校准。");
   table(["自来信起","读到时间"],[["规则预移",ms(item.ruleNs)],["快速预测",ms(item.fast)],["慢答进程开始",ms(item.slow[0])],["慢答进程完成",ms(item.slow[1])],["主进程收到慢答",ms(item.slow[2])],["采纳采样边界",ms(branch.times[branch.apply][0])]]);
   para("文字一次到达，快头在到达格内先完成判断。慢答在首个符合条件的采样边界进入控制。表中时间含实际调度，不能按词元拆成语音时延。");
   head("原始两图读出");
   table(["缓存","原左卡","原右卡"],branch.read.map((row,k)=>[k?"第二张":"第一张",...row.map(n=>n.toFixed(4))]));
 }
 function ledger(){
  head("命令签发与排空");
  table(["格","来信相对时间","等待慢答",lab,"生效格"],a.actions.map((v,i)=>[i,rel(i),verbs[v],verbs[b.actions[i]],i+branch.lag]));
  para("在途命令后的数字是剩余格数。每格先兑现已到期动作，再读屏与派发。零移动的等待没有位移。第 16 格为截止，尾部仍会排空。");
 }
 if(mode==="info"){
  txt("dialogTitle","如何读这次对照");
  head("任务和时间轴");
  para("每句是独立的合成中文文字。初始任务是将已拖起的副本放到第一次亮起的卡片上。模型先看 24 帧，保留其中两帧。");
  table(["图例","含义"],[["两块深色矩形","卡片。用青色和粉色标记辨认换位后的身份"],["黄色外框","该张卡片在历史帧亮起"],["白色光标内的橙块","正在握持的素材副本"],["下方蓝圈","AI 标注，任务要求保留"],["上方橙灯转绿","允许松手放置"]]);
  para("画面按实际签发的动作重建，未连接真实桌面。格号从 0 开始。界面将文字收到的时刻记为零，显示相对时间。两路在同一格收到同一个慢答。右侧展示全程的测量摘要，即使时间线还在来信之前也会显示结论。");
  para("等待慢答会拦住这段时间的所有新动作。快速预测将三个字符模型的概率取平均，达标后只可先移动。箭头按收信格的目标卡位置标示，实际下发看左侧签发栏。已签发的命令仍按延迟生效。按住或取消时多余动作会导致失分。卡片换位后，目标仍跟着卡片标记。");
  head("完整样本与跳转规则");
  table(["方法","整句 8 支全过","单独分支"],Object.keys(names).map(k=>[names[k],data.totals[k][0]+" / 80",data.totals[k][1]+" / 640"]));
  para("80 句明确要求分别测试两种来信时间、两种亮起顺序和两种换位条件。另 16 句歧义只呈现风险，不判成败。此前所有开发题都未放在这里。");
  para("前两项跳转按实测顺序找第 4 格来信下，一方四支全成、另一方有失败的首句，再取第一个分歧分支。先左后右优先，不换位优先。句内改口取首个两次改变主意的句子。歧义取首个慢答未选择无法判断的句子。这些例子用来解释差异。");
  head("操作方式与核验");
  para("拖动进度条或使用左右键走一格。空格播放或暂停，Home 回到开头，End 显示排空后的状态。可用下拉菜单逐句查看 96 句并切换真实测过的分支。");
  para("实测记录 SHA-256 "+data.trace+"。导出时以实际动作重放原仿真器，并核对公开分支表和汇总。回放不会执行模型、发送输入或访问网络。");
 }else if(mode==="scores"){
   txt("dialogTitle","模型读出与实测耗时");scoreInfo();stepInfo();ledger();
 }else{
   txt("dialogTitle","签发、生效与原始动作分数");stepInfo();ledger();scoreInfo();
 }
 $("modal").showModal();$("modal").scrollTop=0;
}
for(const x of data.items){
 const opt=document.createElement("option");opt.value=x.rank;opt.textContent=String(x.rank+1).padStart(2,"0")+"  "+x.text;$("which").appendChild(opt);
}
for(const el of document.querySelectorAll("[data-pick]"))el.onclick=()=>choose(...data.shortcuts[el.dataset.pick],"learned");
$("which").onchange=()=>jump(Number($("which").value));
$("prevCase").onclick=()=>jump(item.rank-1);$("nextCase").onclick=()=>jump(item.rank+1);
for(const k of ["receipt","order","swap","role"])$(k).onchange=adjust;
$("play").onclick=toggle;$("scrub").oninput=()=>move(Number($("scrub").value));
$("back").onclick=()=>move(tick-1);$("next").onclick=()=>move(tick+1);
$("home").onclick=()=>move(0);$("end").onclick=()=>move(limit());
$("atText").onclick=()=>move(branch.receipt);$("atSlow").onclick=()=>move(branch.apply);
$("info").onclick=()=>inspect("info");$("audit").onclick=()=>inspect("step");$("modelData").onclick=()=>inspect("scores");
$("close").onclick=()=>$("modal").close();
document.addEventListener("keydown",ev=>{
 if($("modal").open||ev.ctrlKey||ev.altKey||ev.metaKey||/SELECT|INPUT|TEXTAREA/.test(ev.target.tagName))return;
 if(ev.key===" "&&ev.target.tagName==="BUTTON")return;
 const actions={ArrowLeft:()=>move(tick-1),ArrowRight:()=>move(tick+1),Home:()=>move(0),End:()=>move(limit())," ":toggle};
 if(Object.hasOwn(actions,ev.key)){ev.preventDefault();actions[ev.key]()}
});
choose(...data.shortcuts.rescue,"learned");
</script></body></html>'''
