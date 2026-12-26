// The offline HTML contains only the verified local page and its formal trials.
const el=id=>document.getElementById(id);
const text=(id,value)=>{el(id).textContent=value};
const t=(zh,en)=>english?en:zh;
const ns=x=>Math.round(x*1e6);
const ms=n=>n==null?"—":(n/1e6).toFixed(3);
const signed=n=>n==null?"—":`${n>=0?"+":""}${ms(n)}`;
const detail=(r,i)=>data.events[r.run][i];
const trace=(r,i)=>data.traces[r.run].windows[i];
const hit=e=>e.strict_downstream.consumed?.ns;
const options=["AR","AS","AF","SF","FR","SR"];
const groups=new Map();
for(const r of data.trials){
  const key=`${r.seed}/${r.duration_ms}/${r.pair}`;
  if(!groups.has(key))groups.set(key,{});
  groups.get(key)[r.arm]=r;
}
let english=false,group=[],current=0,windowIndex=0,time=0,anim=0,sides=[];
function arm(k){
  return {A:t("原优先","Original priority"),S:t("原限频","Stock pacing"),
    F:t("立即重算","Immediate"),R:t("保留下次优先","Reserved priority")}[k];
}
function verdict(key){
  return {absent:t("无提议","Absent"),abstain:t("弃权","Abstain"),late:t("过窗","Late"),
    wrong:t("位置不符","Wrong"),aligned_non_strict:t("位置对，来源或时限不符","Aligned, non-strict"),
    strict:t("严格正确","Strict hit")}[key];
}
function option(id,value,label){el(id).add(new Option(label,value))}
function setup(){
  const pair=el("role").value||"AR",filter=el("filter").value||"all",view=el("view").value||"current";
  document.documentElement.lang=english?"en":"zh-CN";
  document.title=`OpenSkydive · ${data.name}`;
  text("brand",`OPENSKYDIVE   /   ${data.name.toUpperCase()}`);
  text("heading",t("目标移动后，重新编码有用吗？","Does re-encoding help after a target moves?"));
  text("stats",`${data.trials.length} ${t("请求","requests")} · ${data.trials.length*8} ${t("窗口","windows")}`);
  text("language",t("English","简体中文"));
  text("modeLabel",t("左右对照","Compare arms"));
  text("filterLabel",t("筛选窗口","Filter windows"));
  text("trialLabel",t("配对请求","Paired requests"));
  text("note",t(
    "绿框是本窗评测位置，橙圈是最近一次真实定位。用时间轴查看截图、送达帧和原始来源。A 只记机会；S 保留限频；F 立即重算；R 再给下次区域变化保留优先。首提议的拒绝和再看一次取自已有记录，未触发额外读取。真实模型仅在隔离页面定位，输入、授权和验证接受均未发生。",
    "Green: evaluation target. Orange: latest actual localization. Scrub the latest screenshot, delivered frame or encoded source. A logs opportunities, S retains pacing, F repeats immediately, R also reserves priority for the next change. Rejection and one more read use existing traces only. Real models localized in the isolated page. No input, authorization or verified acceptance."
  ));
  text("speed",t("慢放 1/30 · 以确认时刻为零","1/30× · Relative to acknowledgment"));
  text("legend",t("浅蓝：曝光　深线：30 ms　橙线：当前时刻","Blue: exposure · Dark: 30 ms · Orange: cursor"));
  text("auditCaption",t("查看这对请求的原始模型输出、来源与判断","Inspect raw outputs, sources and decisions for this pair"));
  text("empty",t("没有符合条件的窗口。","No matching windows."));
  el("previous").ariaLabel=t("上一对","Previous pair");
  el("next").ariaLabel=t("下一对","Next pair");
  el("slider").ariaLabel=t("自确认起的纳秒数","Nanoseconds from acknowledgment");
  el("view").ariaLabel=t("显示帧","Frame to display");
  for(const id of ["role","filter","view"])el(id).replaceChildren();
  for(const k of options)option("role",k,`${k[0]} · ${arm(k[0])} / ${k[1]} · ${arm(k[1])}`);
  for(const [k,v]of [
    ["all",t("全部","All")],["different",t("命中不同","Discordant hits")],
    ["miss",t("任一漏检","Any miss")],["wrong",t("位置不符","Wrong proposal")],
    ["repeat",t("重算命中","Hit from repeat")],["known",t("先已定位正确","Earlier alignment")],
    ["cross",t("仅跨界","Crossing only")],["abstain",t("再看仍弃权","Abstain after retry check")]
  ])option("filter",k,v);
  for(const [k,v]of [
    ["current",t("最近截图","Latest capture")],["delivery",t("送达帧","Delivered frame")],
    ["source",t("编码来源","Encoded source")],["entry",t("入口帧","Entry frame")]
  ])option("view",k,v);
  el("role").value=pair;el("filter").value=filter;el("view").value=view;
  rebuild();
}
function matches(runs,i){
  const events=runs.map(r=>detail(r,i)),hits=events.map(e=>hit(e)!=null);
  const notes=runs.map(r=>trace(r,i));
  return {all:true,different:hits[0]!==hits[1],miss:!hits.every(Boolean),wrong:events.some(e=>e.routes.wrong.length),
    repeat:notes.some(x=>x.strict_from_repeat),known:notes.some(x=>x.strict_after_aligned),
    cross:events.some((e,k)=>!hits[k]&&e.visible_downstream.consumed),
    abstain:notes.some(x=>x.policies.one_more.label==="abstain")}[el("filter").value];
}
function rebuild(){
  pause();
  const old=group[current]?.key,contr=el("role").value;
  text("explain",`${contr[0]} / ${contr[1]} · ${t("圆点为严格命中，方块为漏检","Dot: strict hit, square: miss")}`);
  group=[];el("trial").replaceChildren();
  for(const [key,obj]of groups){
    const runs=[obj[contr[0]],obj[contr[1]]],r=runs[0];
    const windows=r.windows.map((w,i)=>i).filter(i=>matches(runs,i));
    if(windows.length===0)continue;
    const order=Object.values(obj).sort((a,b)=>a.position-b.position).map(x=>x.arm).join("");
    option("trial",group.length,`${r.seed} · ${r.duration_ms} ms · ${t("轮","Round")} ${r.pair} · ${order} · ${windows.length}/8`);
    group.push({runs,windows,key});
  }
  const empty=group.length===0;
  el("empty").hidden=!empty;el("content").hidden=empty;el("trial").disabled=empty;
  el("previous").disabled=el("next").disabled=empty;
  if(empty){current=0;sides=[];el("pair").replaceChildren();text("json","");return}
  const index=group.findIndex(g=>g.key===old);
  choose(Math.max(0,index),index<0?null:windowIndex);
}
function pause(){cancelAnimationFrame(anim);anim=0;text("play",t("播放","Play"))}
function choose(index,focus){
  pause();current=index;el("trial").value=String(index);
  const {runs,windows}=group[index];
  windowIndex=windows.includes(focus)?focus:windows[0];
  el("previous").disabled=index===0;el("next").disabled=index===group.length-1;
  text("command",runs[0].command);
  const gap=detail(runs[1],windowIndex).exposure_ns-detail(runs[0],windowIndex).exposure_ns;
  text("caption",`${t("窗口","Window")} ${windowIndex+1} / 8 · ${t("曝光差","Exposure gap")} ${signed(gap)} ms · ${
      Math.abs(gap)<=1500000?t("曝光匹配","Matched exposure"):t("超出 1.5 ms","Outside 1.5 ms")}`);
  el("strip").replaceChildren();
  runs[0].windows.forEach((_,i)=>{
    const b=document.createElement("button");b.textContent=`${i+1} `;
    b.disabled=!windows.includes(i);b.setAttribute("aria-pressed",String(i===windowIndex));
    const labels=[];
    for(const r of runs){
      const mark=document.createElement("i"),lag=hit(detail(r,i));
      if(lag==null)mark.className="miss";
      labels.push(`${r.arm} ${lag==null?t("漏检","Miss"):ms(lag)+" ms"}`);b.append(mark);
    }
    b.ariaLabel=`${i+1} · ${labels.join(" · ")}`;b.title=labels.join(" · ");
    b.onclick=()=>choose(index,i);el("strip").append(b);
  });
  el("pair").replaceChildren();
  sides=runs.map(r=>side(r,windowIndex));
  el("slider").min=String(Math.min(-25000000,...sides.flatMap(s=>s.entries.map(x=>x.time))));
  el("slider").max=String(Math.max(...sides.map(s=>s.e.exposure_ns+20000000),...sides.flatMap(s=>s.entries.map(x=>x.time)),...sides.map(s=>s.d.policies.one_more.ns??0)));
  render(Math.min(...sides.map(s=>s.e.exposure_ns))-1);updateJson();
}
function branch(g){
  return {stock:t("常规路径","Stock"),shadow:t("仅记录","Shadow"),paced:t("限频重算","Paced attempt"),
    repeat:t("立即重算","Repeat"),reserve:t("保留优先","Reserve")}[g.branch];
}
function side(r,i){
  const w=r.windows[i],e=detail(r,i),d=trace(r,i),start=ns(w.ack),lag=hit(e);
  const node=document.createElement("article");node.dataset.run=r.run;
  node.innerHTML=`<div class="row"><h2></h2><div class="tag"></div></div>
    <div class="labels"><small class="bounds"></small><small class="budget"></small></div>
    <div class="visual"><img><span class="target"></span><span class="proposal" hidden></span></div>
    <div class="labels"><span class="imageName"></span><span class="actual"></span></div>
    <div class="chart"><i class="duration"></i><i class="cutoff"></i><i class="cursor"></i></div>
    <div class="timing"></div><div class="summary"></div><div class="shadow tools" style="margin:8px 0;font-size:13px"></div>
    <div class="selected"></div><div class="evidence"></div><small class="plan"></small>`;
  const get=s=>node.querySelector(s);
  get("h2").textContent=`${r.run} · ${arm(r.arm)}`;
  get(".tag").textContent=lag==null?t("严格漏检","Strict miss"):`${t("严格定位","Strict")} ${ms(lag)} ms`;
  get(".tag").classList.toggle("miss",lag==null);
  get(".bounds").textContent=`${t("曝光","Exposure")} ${ms(e.exposure_ns)} ms · ${w.busy?t("解码中","Decoding"):t("部分覆盖","Partial decode")}`;
  get(".budget").textContent=`Reader × ${r.timings.reader.length} · ${t("机会","Opportunities")} ${r.reencode.entries.at(-1).used}/8`;
  position(get(".target"),r.expected_centers[w.state]);
  for(const [name,n]of [
    [t("首次位置正确","First aligned"),d.first_aligned_ns],
    [t("严格发布","Strict signal"),e.strict_publish_ns],
    [t("严格读取","Strict read"),e.strict_downstream.retrieved?.ns],
    [t("严格定位","Strict locate"),lag]
  ]){
    const cell=document.createElement("div"),title=document.createElement("small"),value=document.createElement("b");
    title.textContent=name+" · ms";value.textContent=ms(n);cell.append(title,value);get(".timing").append(cell);
  }
  const why={
    not_returned:t("合格帧未送达","Eligible frame not returned"),
    reused_crossing:t("沿用跨界来源","Reused crossing source"),
    other_unencoded:t("合格帧未编码","Eligible frame not encoded"),
    no_capture:t("无合格帧","No eligible capture"),late:t("编码过晚","Late encoding"),
    not_published_in_time:t("发布过晚","Late publication"),wrong_prediction:t("预测不符","Wrong prediction")
  };
  const cause=lag==null?(why[d.path]??d.path):(d.strict_from_repeat?t("重算命中","Hit from repeat"):t("新来源命中","New source hit"));
  get(".summary").textContent=`${cause} · ${t("放宽起点","Relaxed start")} ${ms(e.visible_downstream.consumed?.ns)} ms · ${t("不符","Wrong")} ${e.routes.wrong.length}/${e.routes.proposals}`;
  for(const [k,v] of [["retain",t("首提议","First")],["reject",t("过期即弃","Reject stale")],["one_more",t("最多再看一次","One more")]]){
    const picked=d.policies[k],jump=document.createElement("button");
    jump.dataset.policy=k;
    jump.textContent=`${v}: ${verdict(picked.label)}`;
    if(picked.ns==null)jump.disabled=true;
    else{
      jump.textContent+=` · ${ms(picked.ns)} ms`;
      jump.title=`${t("查看实际读取","Show actual read")} #${picked.seq}`;
      jump.onclick=()=>{pause();render(picked.ns)};
    }
    get(".shadow").append(jump);
  }
  const dec=r.decoding[0];
  get(".plan").textContent=`Qwen · ${dec.raw} · ${ms(ns(dec.end)-ns(dec.start))} ms`;
  const entries=[];
  r.publications.forEach((p,j)=>{
    const gate=r.reencode.entries[j],read=r.readings[j],q=r.subscription.wakes.find(x=>x.seq===p.seq);
    const end=q?.decision.at??p.published_at??p.terminal_at;
    const at=ns(end)-start;
    if(at< -25000000||ns(gate.begin)-start>Math.max(e.exposure_ns+20000000,d.policies.one_more.ns??0))return;
    const b=document.createElement("button"),a=document.createElement("span"),z=document.createElement("span");
    a.textContent=`#${p.seq} ← #${p.source} · ${branch(gate)} · ${read.reason}`;
    z.textContent=`${q?q.decision.kind+" "+(q.decision.xy?.join(",")??"—"):p.status==="published"?t("未读取","Unread"):t("排空丢弃","Discard")} · ${signed(at)} ms`;
    b.classList.toggle("wrong",e.routes.wrong.some(m=>m.seq===p.seq));
    b.append(a,z);b.onclick=()=>{pause();render(at)};get(".evidence").append(b);
    entries.push({b,time:at,p,gate,read,q});
  });
  el("pair").append(node);
  return {r,e,d,w,start,node,entries,get};
}
function position(node,xy){node.style.left=`${xy[0]*100/960}%`;node.style.top=`${xy[1]*100/576}%`}
function explain(entry,r,start,box){
  if(box.dataset.seq===String(entry?.p.seq))return;
  box.dataset.seq=String(entry?.p.seq);box.replaceChildren();
  if(!entry)return;
  const {p,gate,read,q}=entry,source=r.captures[p.source-1],origin=r.readings.find(v=>v.seq===p.source);
  const when=x=>signed(ns(x)-start);
  const add=(key,value,prior=false)=>{
    const span=document.createElement("span");span.textContent=`${key} ${value}`;
    if(prior)span.className="past";box.append(span);
  };
  const title=document.createElement("b");
  title.textContent=`${branch(gate)} · ${t("入口","Entry")} #${gate.entry_seq} → #${p.seq} · ${t("额度","Budget")} ${gate.used}/8`;
  box.append(title,document.createElement("br"));
  add(t("来源","Source"),`#${p.source} ${when(source.start)} → ${when(source.end)}`,ns(source.start)<start);
  if(gate.pace)add(gate.pace.skip?t("跳过等待","Bypassed"):gate.pace.waited?t("实际等待","Waited"):t("无需等待","No wait"),`${when(gate.pace.start)} → ${when(gate.pace.end)}`);
  if(read.seq!==gate.entry_seq)add(t("换帧","Replaced"),r.captures[gate.entry_seq-1].rgb===r.captures[p.seq-1].rgb?t("同图","Same RGB"):t("异图","Changed RGB"),true);
  add("Reader",`${when(origin.start)} → ${when(origin.end)}`);
  add(t("分数","Score"),origin.scores[0].toFixed(5));
  if(p.status==="published")add(t("发布","Published"),when(p.published_at));
  if(q){
    add(t("读取","Read"),`${when(q.read.start)} → ${when(q.read.end)}`);
    add(t("定位","Located"),when(q.decision.at));
  }
}
function render(next){
  const slider=el("slider"),lo=Number(slider.min),hi=Number(slider.max);
  time=Math.max(lo,Math.min(Math.round(next),hi));slider.value=String(time);text("time",signed(time)+" ms");
  const pct=x=>`${100*(x-lo)/(hi-lo)}%`;
  for(const {r,e,start,get,entries}of sides){
    const q=r.subscription.wakes.findLast(w=>ns(w.decision.at)<=time+start);
    const view=el("view").value,entry=q&&r.readings.find(o=>o.seq===q.seq);
    const seq=q&&{delivery:q.seq,source:q.source,entry:entry.entry_seq}[view];
    const frame=view==="current"?r.captures.findLast(c=>ns(c.end)<=time+start):seq?r.captures[seq-1]:null;
    const img=get("img");img.hidden=!frame;img.alt=el("view").selectedOptions[0].text;
    if(frame&&img.dataset.rgb!==frame.rgb){img.dataset.rgb=frame.rgb;img.src=`images/${frame.rgb}.png`}
    const proposal=get(".proposal"),xy=q?.decision.xy;proposal.hidden=!xy;
    if(xy)position(proposal,xy);
    get(".target").hidden=time<0||time>=e.exposure_ns;
    get(".imageName").textContent=frame?`${t("截图","Frame")} #${frame.seq} · ${signed(ns(frame.start)-start)} → ${signed(ns(frame.end)-start)}`:"—";
    get(".actual").textContent=q?`${t("送达","Delivery")} #${q.seq} ← ${t("来源","Source")} #${q.source}`:"";
    get(".duration").style.left=pct(0);get(".duration").style.width=`${100*e.exposure_ns/(hi-lo)}%`;
    get(".cutoff").style.left=pct(30000000);get(".cursor").style.left=pct(time);
    const last=entries.findLast(x=>x.time<=time);
    entries.forEach(x=>x.b.classList.toggle("active",x===last));
    explain(last,r,start,get(".selected"));
  }
}
function updateJson(){
  text("json",el("audit").open?JSON.stringify(sides.map(s=>({score:s.e,diagnostic:s.d,raw:s.r})),null,2):"");
}
el("play").onclick=()=>{
  if(anim){pause();return}
  if(time===Number(el("slider").max))render(Number(el("slider").min));
  const base=performance.now(),start=time;text("play",t("暂停","Pause"));
  function tick(ts){
    render(start+Math.max(ts-base,0)*1e6/30);
    if(time>=Number(el("slider").max))pause();else anim=requestAnimationFrame(tick);
  }
  anim=requestAnimationFrame(tick);
};
el("slider").oninput=e=>{pause();render(Number(e.target.value))};
el("view").onchange=()=>render(time);
el("previous").onclick=()=>choose(current-1);el("next").onclick=()=>choose(current+1);
el("role").onchange=el("filter").onchange=rebuild;
el("trial").onchange=e=>choose(Number(e.target.value));
el("language").onclick=()=>{english=!english;setup()};
el("audit").ontoggle=updateJson;
setup();
