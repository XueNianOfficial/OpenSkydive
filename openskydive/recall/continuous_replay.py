"""Export an offline Recall trajectory viewer. No policy execution or browser needed."""

import argparse
import json

from ..atlas import NAMES
from . import COMMANDS, OUT


def _session(run, folder):
    """Index by capture, preserving multiple ordered commands on a single frame."""
    journal = run["journal"]
    seed = journal["run"]
    if not isinstance(seed, str) or not seed.isascii() or not seed.isdecimal():
        raise ValueError("expected numeric session ID")
    frames = []
    pairs = zip(journal["captures"], journal["readings"], strict=True)
    for seq, (shot, reading) in enumerate(pairs, 1):
        if shot["seq"] != seq or reading["seq"] != seq:
            raise ValueError("out-of-order capture or reading")
        image = folder / seed / f"{seq}.jpg"
        if not image.is_file():
            raise FileNotFoundError(image)
        frames.append(
            {
                "seq": seq,
                "start": shot["start"],
                "capture": shot["end"] - shot["start"],
                "vision": reading["end"] - reading["start"],
                "scores": reading["scores"],
                "commands": [],
                "phase": "初始化",
                "group": 0,
            }
        )

    def frame(seq):
        if type(seq) is not int or not 1 <= seq <= len(frames):
            raise ValueError("unknown frame")
        return frames[seq - 1]

    for row in run["commands"]:
        frame(row["seq"])["commands"].append(row)
    rounds = []
    previous = 0
    for index, (turn, action) in enumerate(
        zip(run["rounds"], journal["actions"], strict=True), 1
    ):
        first = action["seq"]
        resume, switch = turn["queries"]
        if not previous < first < resume < switch:
            raise ValueError("overlapping or unordered round")
        frame(first)["phase"] = "暂停"
        frame(action["draft_seq"])["phase"] = "草稿"
        for check in action["checks"]:
            item = frame(check["seq"])
            item["phase"] = "验证"
            item["check"] = check
        if turn["revision"]:
            frame(turn["revision"]["seq"])["phase"] = "改口"
        for seq, phase in ((resume, "恢复"), (switch, "切换")):
            item = frame(seq)
            item["phase"] = phase
            if sum("expected" in c for c in item["commands"]) != 1:
                raise ValueError("expected exactly one click query")
        for seq in range(first, switch + 1):
            frame(seq)["group"] = index
        rounds.append(dict(turn, action=action))
        previous = switch
    if not rounds or previous != len(frames):
        raise ValueError("incomplete session")
    return {"seed": seed, "frames": frames, "rounds": rounds, "shadow": run["shadow"]}


def export(report, folder):
    """Write the viewer beside the existing <seed>/<seq>.jpg folders."""
    sessions = [_session(run, folder) for run in report["runs"]]
    if not sessions or len({s["seed"] for s in sessions}) != len(sessions):
        raise ValueError("expected unique sessions")
    data = {
        "names": [*NAMES, "等待"],
        "commands": COMMANDS,
        "sessions": sessions,
        "mode": report.get("mode", "pilot"),
    }
    packed = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    path = folder / "index.html"
    # A closing script tag embedded in a log must stay inside the JSON block.
    page = VIEWER.replace("/*DATA*/", packed.replace("<", r"\u003c"))
    path.write_text(page, encoding="utf8")
    return path


def main():
    from .continuous import report_name

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "fresh", "reuse"), default="pilot")
    args = parser.parse_args()
    stem = report_name(args.mode)
    report = json.loads((OUT / f"{stem}.json").read_bytes())
    if report.get("mode", "pilot") != args.mode:
        raise ValueError("wrong trajectory mode")
    print(export(report, OUT / stem))


VIEWER = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>Recall · 连续会话回看</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#173044;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1520px;margin:auto;padding:2vw}header,.bar,nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header,.spread{justify-content:space-between}header{margin-bottom:14px}h1{font-size:25px;margin:0}
small{color:#17675c;letter-spacing:.15em;font-weight:700}h2{font-size:17px;margin:0}
section{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(398px,1fr);gap:16px;align-items:start}
article{min-width:0;border:1px solid #dce5eb;border-radius:13px;padding:16px;background:white}
button,select{font:inherit;color:inherit;background:white;border:1px solid #cbd8e0;padding:6px 10px;border-radius:7px;cursor:pointer;max-width:100%}
button:hover:not(:disabled),select:hover{border-color:#14665d}button:disabled{opacity:.45;cursor:default}
button.active,#play{background:#14665d;color:white;border-color:#14665d}#slider{flex:1;min-width:70px;accent-color:#17675c}
img{display:block;width:100%;aspect-ratio:5/3;border-radius:7px;background:#142541;margin:12px 0}
nav{gap:5px;margin:12px 0}nav button,td button,#revision button{font-size:13px;padding:4px 8px}
p{color:#536a7b;margin:.55em 0;overflow-wrap:anywhere}#info,#vision,#latency{font-size:14px}
aside{border-left:4px solid #14665d;background:#e8f7f2;padding:11px 13px;margin-bottom:14px}
aside p{margin:.25em 0}#revision{color:#924904}hr{border:0;border-top:1px solid #dae4e7;margin:15px 0}
table{width:100%;font-size:14px;border-collapse:collapse}th,td{padding:6px 4px;border-bottom:1px solid #dae4e7;text-align:left;overflow-wrap:anywhere}
tr.current{background:#e8f7f2}.good{color:#0b695d}.bad{color:#ad4818}summary{cursor:pointer;font-weight:600}
details{margin-top:10px}pre{font:13px/1.65 Consolas,monospace;background:#eff5f7;padding:11px;border-radius:6px;white-space:pre-wrap;overflow-wrap:anywhere;margin:7px 0}
[hidden]{display:none!important}@media(max-width:950px){section{grid-template-columns:1fr}article{padding:12px}}
@media(max-width:510px){body{font-size:14px}button,select{padding:6px}table{font-size:13px}td button{padding:4px}main{padding:10px}h1{font-size:21px}}
</style></head><body>
<main>
<header><div><small id="brand"></small><h1>连续会话回看</h1></div>
<div class="bar"><button id="prev">上一会话</button><select id="cases" aria-label="会话"></select><button id="next">下一会话</button></div></header>
<section><article>
<div class="bar spread"><div class="bar"><button id="prevRound">上一轮</button><select id="rounds" aria-label="轮次"></select><button id="nextRound">下一轮</button></div>
<strong id="counter"></strong></div>
<img id="shot" alt="Relay 隔离桌面观测截图">
<div class="bar"><button id="play">播放</button><button id="back">上一帧</button><input id="slider" type="range" min="1" aria-label="帧序号"><button id="fwd">下一帧</button></div>
<nav id="ticks" aria-label="本轮截帧"></nav>
<div id="vision"></div><p id="info"></p>
<hr><h2>本帧 · Delta 原始输出</h2><p id="latency"></p><pre id="raw"></pre>
<details><summary>视觉读取头原始分数</summary><pre id="scores"></pre></details>
</article><article>
<aside><h2 id="title"></h2><p id="decision"></p><div id="revision"></div></aside>
<div id="review">
<h2>保存验证</h2><p id="save"></p>
<table><thead><tr><th>帧</th><th>提交后 ms</th><th>判定</th><th>不一致概率</th></tr></thead><tbody id="checks"></tbody></table>
<hr><h2>实际点击</h2>
<table><thead><tr><th>帧</th><th>应到</th><th>提议</th><th>实际打开</th><th>判定</th></tr></thead><tbody id="clicks"></tbody></table>
<p id="timing"></p><pre id="steps"></pre>
<details><summary>各策略在相同观测上的提议</summary><p>只有 Delta 派发了点击。其余策略仅回放相同的观测与写入事件。</p>
<table><thead><tr><th>策略</th><th>恢复</th><th>切换</th><th>会话命中</th></tr></thead><tbody id="shadow"></tbody></table></details>
</div>
<p id="session"></p></article></section>
<p>离线回看 · 画面为操作前的观测，右侧汇总整轮结果。点击帧号定位。播放按每帧 0.8 秒展示，不代表实测耗时。方向键逐帧，空格播放或暂停。</p>
</main>
<script type="application/json" id="data">/*DATA*/</script>
<script>
"use strict";
const $=id=>document.getElementById(id),data=JSON.parse($("data").textContent);
const conditions={clean:"完整保存",delay:"延迟保存",refuse:"保存被拒",corrupt:"末字截断",supersede:"等待中改口"};
const verdicts={wait:"等待",retry:"重试",accept:"通过"},roles=["工作窗口","备用窗口"];
const ms=x=>x.toFixed(3)+" ms",app=c=>c==="-"?"等待":c===">"?"翻页":data.names[c.charCodeAt(0)-65]??c;
const text=(id,value)=>{$(id).textContent=value};
const pickMax=v=>v.indexOf(Math.max(...v));
const clicked=q=>q.opens.length===1 && q.opens[0]===q.expected && q.window===q.expected &&
  q.events.length>0 && q.events.every(e=>e.outcome==="applied");
let run,idx,seq,group,timer;
function jumpButton(n,label){
  const button=document.createElement("button");
  button.textContent=label;button.onclick=()=>pick(n);return button;
}
function line(id,values,n){
  const tr=$(id).insertRow();
  if(n===seq)tr.className="current";
  if(n)tr.insertCell().append(jumpButton(n,n));
  for(const v of values)tr.insertCell().textContent=v;
  return tr;
}
function query(n){return run.frames[n-1].commands.find(c=>"expected" in c)}
function summary(r){
  const a=r.action,rev=r.revision,qs=r.queries.map(query);
  text("title","第 "+group+" 轮 · "+conditions[r.condition]+" · "+app(r.goal));
  text("decision",(r.intact?"内容完整":"内容未完整保存")+" · "+(r.decision==="committed"?"工作书签已更新":"工作书签未更新")+
    " ("+r.decision+")。重复回执 "+r.duplicate+"。");
  const change=$("revision");change.replaceChildren();
  if(rev.seq){
    change.append(jumpButton(rev.seq,"改口 · 帧 "+rev.seq)," "+roles[r.original_role]+" → "+roles[1-r.original_role]+
      "，处理 "+ms(rev.processed-rev.at)+"，发生于 "+ms(rev.at)+"。");
  }else if(r.condition==="supersede")change.textContent="未在等待期间捕获改口。";
  text("save","发起至提交 "+ms(a.sent-a.issue)+"　回执处理 "+ms(r.end-r.start)+(a.timed_out?"　验证超时":""));
  $("checks").replaceChildren();
  for(const c of a.checks)line("checks",[(c.at-a.sent).toFixed(2),verdicts[c.verdict]??c.verdict,c.mismatch?.toFixed(5)??"—"],c.seq);
  $("clicks").replaceChildren();
  const steps=[];
  for(const q of qs){
    const ok=clicked(q),tr=line("clicks",[app(q.expected),data.names[q.proposal],q.opens.map(app).join(" → ")||"无",ok?"通过":"失败"],q.seq);
    tr.lastChild.className=ok?"good":"bad";
    steps.push("帧 "+q.seq+" · "+data.commands[q.event]+"　最终窗口 "+app(q.window));
    for(const s of q.steps)steps.push(s.op+" "+(s.xy?JSON.stringify(s.xy):"")+(s.ms!=null?"　"+ms(s.ms):""));
    steps.push(q.events.map(e=>app(e.event)+" ("+e.outcome+")").join(" → ")||"未派发点击","");
  }
  text("steps",steps.join("\n").trim());
  text("timing","观测至点击　恢复 "+ms(qs[0].observe_click_ms)+"　切换 "+ms(qs[1].observe_click_ms));
  $("shadow").replaceChildren();
  for(const [name,s] of Object.entries(run.shadow)){
    const i=2*(group-1);
    line("shadow",[name,app(s.proposals[i]),app(s.proposals[i+1]),s.correct+" / "+s.proposals.length]);
  }
}
function output(f){
  const fg=f.scores.slice(13,25),status=f.scores.slice(25);
  text("vision","视觉预测　"+data.names[pickMax(fg)]+"　"+["已就绪","处理中","未生效","已保存"][pickMax(status)]);
  text("info","采集起点 "+ms(f.start)+"　截图 "+ms(f.capture)+"　视觉 "+ms(f.vision));
  const raw=[],latency=[];
  for(const c of f.commands){
    if(c.verified){raw.push("已验证的工作书签写入，本次写入未记录 logits。");continue}
    latency.push(data.commands[c.event]+" "+ms(c.ms));
    if(c.observe_policy_ms!=null)latency.push("观测至提议 "+ms(c.observe_policy_ms),"观测至点击 "+ms(c.observe_click_ms));
    raw.push(data.commands[c.event]+" → "+data.names[c.proposal]+" · logits\n"+c.logits.join("  "));
  }
  if(f.commands.some(c=>c.logits))raw.push("顺序　"+data.names.join(" / "));
  if(f.check)raw.push("验证概率 [通过，等待，重试]\n"+f.check.raw.join("  ")+
    (f.check.mismatch==null?"":"\n不一致概率 "+f.check.mismatch));
  text("latency",latency.join("　"));
  text("raw",raw.join("\n\n")||"此帧只采集画面，未产生策略输出。");
  text("scores","按钮 / 前台窗口 / 状态\n"+[f.scores.slice(0,13),fg,status].map(a=>a.join("  ")).join("\n\n"));
}
function draw(n){
  seq=Math.max(1,Math.min(n,run.frames.length));
  const f=run.frames[seq-1];group=f.group;
  $("shot").src=run.seed+"/"+seq+".jpg";$("slider").value=seq;$("rounds").value=group;
  text("counter",f.phase+" · 帧 "+seq+" / "+run.frames.length);
  $("prevRound").disabled=!group;$("nextRound").disabled=group===run.rounds.length;
  $("back").disabled=seq===1;$("fwd").disabled=seq===run.frames.length;
  $("ticks").replaceChildren();
  for(const tick of run.frames.filter(t=>t.group===group)){
    const button=jumpButton(tick.seq,tick.seq+" "+tick.phase);
    if(tick.seq===seq)button.className="active";
    $("ticks").append(button);
  }
  output(f);
  $("review").hidden=!group;
  if(group)summary(run.rounds[group-1]);
  else{
    text("title","初始化书签");
    text("decision","记住工作和备用窗口，然后选中工作窗口。此时还未发起保存。");
    text("revision","");
  }
}
function pause(){clearInterval(timer);timer=null;text("play","播放")}
function pick(n){pause();draw(n)}
function turn(i){pick(i===0?1:run.rounds[i-1].action.seq)}
function toggle(){
  if(timer){pause();return}
  if(seq===run.frames.length)draw(1);
  text("play","暂停");
  timer=setInterval(()=>{draw(seq+1);if(seq===run.frames.length)pause()},800);
}
function load(i){
  idx=i;run=data.sessions[i];$("cases").value=i;
  $("prev").disabled=i===0;$("next").disabled=i===data.sessions.length-1;
  $("slider").max=run.frames.length;
  $("rounds").replaceChildren(new Option("初始化",0));
  run.rounds.forEach((r,j)=>$("rounds").add(new Option("第 "+(j+1)+" 轮 · "+conditions[r.condition],j+1)));
  const clicks=run.rounds.flatMap(r=>r.queries).map(query);
  text("session","本会话 "+run.rounds.length+" 轮 · 实际点击通过 "+clicks.filter(clicked).length+" / "+clicks.length);
  turn(1);
}
data.sessions.forEach((s,i)=>$("cases").add(new Option((i+1)+" / "+data.sessions.length+" · "+s.seed,i)));
$("prev").onclick=()=>load(idx-1);$("next").onclick=()=>load(idx+1);$("cases").onchange=e=>load(+e.target.value);
$("prevRound").onclick=()=>turn(group-1);$("nextRound").onclick=()=>turn(group+1);$("rounds").onchange=e=>turn(+e.target.value);
$("play").onclick=toggle;$("back").onclick=()=>pick(seq-1);$("fwd").onclick=()=>pick(seq+1);$("slider").oninput=e=>pick(+e.target.value);
document.addEventListener("keydown",e=>{
  if(e.altKey||e.metaKey||e.ctrlKey||e.target.matches("input,select,summary"))return;
  if(e.key==="ArrowLeft")pick(seq-1);
  else if(e.key==="ArrowRight")pick(seq+1);
  else if(e.key===" "&&!e.target.matches("button"))toggle();
  else return;
  e.preventDefault();
});
text("brand","OPENSKYDIVE　 /　 RECALL　 /　 "+({pilot:"初测",fresh:"重新采集",reuse:"复用首帧"}[data.mode]));
load(0);
</script></body></html>
"""


if __name__ == "__main__":
    main()
