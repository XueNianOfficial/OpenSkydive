// Use only the bundled, post-evaluation records. Never drive the OS or call a service.
const $ = id => document.getElementById(id)
const elem = (tag, cls, str, parent) => {
  const el = document.createElement(tag)
  if (cls) el.className = cls
  if (str != null) el.textContent = str
  if (parent) parent.append(el)
  return el
}
const button = (to, str, click, selected, cls) => {
  const el = elem('button', cls, str, to)
  if (selected != null) el.setAttribute('aria-pressed', selected)
  el.onclick = click
  return el
}
const icons = {
  list:'M4 5h2m4 0h10M4 12h2m4 0h10M4 19h2m4 0h10',
  prev:'m15 5-7 7 7 7', next:'m9 5 7 7-7 7',
  back:'M6 5v14m12-14L9 12l9 7Z', ahead:'M18 5v14M6 5l9 7-9 7Z',
  play:'M7 4l12 8-12 8Z', pause:'M8 5v14M16 5v14',
  close:'M6 6l12 12M18 6 6 18'
}
function icon(el, key, label, show=false) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg')
  svg.setAttribute('viewBox','0 0 24 24')
  svg.setAttribute('width',18)
  svg.setAttribute('height',18)
  svg.setAttribute('aria-hidden','true')
  const path = document.createElementNS(svg.namespaceURI,'path')
  path.setAttribute('d',icons[key])
  path.setAttribute('stroke','currentColor')
  path.setAttribute('stroke-linejoin','round')
  path.setAttribute('stroke-linecap','round')
  path.setAttribute('stroke-width',2)
  path.setAttribute('fill',key==='play'?'currentColor':'none')
  svg.append(path)
  el.title = label
  el.setAttribute('aria-label',label)
  el.replaceChildren(svg)
  if (show) el.append(label)
}
const modes = {
  B: [
    [77,1,8,'learned/raw','p3/raw','来不及撤回','Late cancel'],
    [126,1,10,'learned/raw','learned/agree','误执行转述','Quote error'],
    [4,0,15,'learned/raw','learned/agree','正确拦截','Good veto'],
    [23,2,13,'learned/raw','learned/agree','错误拦截','False veto']
  ],
  A: [
    [6,null,null,'learned','p3','学习获益','Learned win'],
    [2,null,null,'learned','p3','学习失利','Learned loss'],
    [4,null,null,'learned','p3','超过期限','Late effect'],
    [9,null,null,'learned','p3','提前发出','Early send']
  ]
}
const languageLabels = ['first','second','hold','cancel','time','unsure']
const panels = ['left','right']
const rates = [.1,.25,.5,1]
let data, entry, sprite, revision=0, language=false, stage='B', index=77, branch=1
let pair=[], tick=8, finalTick=17, detailsTab=0, filter='*', timer=null, rate=0
const i18n = (cn,en) => language ? en : cn
const id = n => '#'+String(n).padStart(3,'0')
const signed = n => (n>0?'+':'')+n
const ms = n => n>0 && n<1000 ? (n/1000).toFixed(1)+' μs' : (n/1e6).toFixed(3)+' ms'
const code = n => n < 0 ? '—' : 't'+n
const act = n => n == null ? '—' : i18n(['等待','左移','右移','松手','取消'],['Wait','Left','Right','Release','Cancel'])[+n]
const intent = k => ({
  first:i18n('第一次亮','First flash'),second:i18n('第二次亮','Second flash'),
  hold:i18n('保持按下','Hold'),cancel:i18n('取消拖动','Cancel'),
  time:i18n('按时间选卡','By time'), unsure:i18n('需澄清','Clarify'),none:i18n('沿用首亮','Original target')
})[k]
const sceneLabel = e => e.truth==='none' ? i18n('无修订','No edit') :
  e.truth==='unsure' ? i18n('含糊','Ambiguous') : i18n('明确','Clear')
const topic = e => {
  if (e.text) return e.text
  const b = policy(e.example[1])
  const key = e.example[0].split('-')[0]
  return ({
    slower:i18n('学习节奏更慢','Learning finishes later'),
    faster:i18n('学习节奏更快','Learning finishes sooner'),
    committed:i18n('新请求到达前已发出终结','Already committed at receipt'),
    deadline:i18n('期限内未完成','Deadline missed'),
    gain:i18n('学习节奏成功，'+b+' 失败','Learning succeeds, '+b+' fails'),
    loss:i18n('学习节奏失败，'+b+' 成功','Learning fails, '+b+' succeeds')
  })[key]+' · '+intent(e.truth)
}
const policy = name => {
  const [pace,guard] = name.split('/')
  const base = ({learned:i18n('学习节奏','Learned'),no_history:i18n('无历史','No history'),
    rule:i18n('规则','Rule'),table:i18n('查表','Lookup')})[pace] || pace.toUpperCase()
  return guard ? base+' · '+(guard==='raw'?i18n('原答','Raw'):i18n('双门','Dual gate')) : base
}
const state = () => entry.branches[branch]
const trajectory = n => state()[pair[n]]
const changed = () => branch&1
const stream = () => branch>>1
const ratio = t => (100*t/finalTick)+'%'
const at = (el,str) => { el.textContent=str; return el }
function failure(t) {
  if (t.success) return i18n('操作达标','Action passed')
  if (t.presigned) return i18n('收件前已发出','Already sent')
  if (t.late) return i18n('生效超时','Too late')
  if (t.wrong_cancel) return i18n('误取消','Wrong cancel')
  if (t.wrong) return i18n('落错位置','Wrong drop')
  if (t.held) return i18n('仍在按住','Still held')
  if (t.extras) return i18n('多余操作','Extra actions')
  return i18n('操作失败','Action failed')
}
function explanation() {
  const a=trajectory(0), b=trajectory(1)
  if (stage==='B' && index===77 && branch===1 && pair.join() === 'learned/raw,p3/raw')
    return i18n('两边都听懂了取消。左边在第 6 格已发出松手，第 7 格才收到消息，第 8 格落地。右边第 9 格发出取消，第 11 格生效。',
      'Both classified the request correctly. The left side sent release at t6, before the message at t7. It landed at t8. The right side sent cancel at t9 and stopped at t11.')
  if (stage==='B' && index===126 && a.cancel && b.cancel)
    return i18n('这句话只是在转述。原答和双门都把引语当作当前指令，最终取消了拖动。',
      'This is reported speech. Both policies acted on the quoted instruction and cancelled the drag.')
  if (a.answer!==b.answer && b.answer==='unsure' && !b.presigned)
    return entry.truth==='unsure' ? i18n('右侧选择先澄清，避免把信息不足的话当成操作许可。','The right side withheld action to clarify an ambiguous message.') :
      i18n('这是一条明确指令。右侧选择先澄清，拦住了原本可执行的请求。','The message is clear. The right side asks for clarification and withholds action.')
  if (stage==='A' && entry.receipt<0) return i18n('没有新请求。比较不同节奏能否及时把副本放在第一次亮的卡片上。','No revision. Compare how quickly each policy reaches the first card that lit up.')
  if (stage==='A') return i18n('本组直接给出目标与延迟，比较相同场景下的操作节奏。没有语言模型调用。','Goal and delay are supplied directly. This comparison isolates motor pacing without a language model.')
  return i18n('从拖动副本开始。比较同一条中文输入下，不同策略怎样处理已发出和待发出的动作。',
    'Both sides start dragging a copy. Compare queued and newly issued actions for the same Chinese message.')
}
function conditions() {
  const to = $('conditions')
  to.replaceChildren()
  const sets = [
    [4,i18n('首亮','First'),[i18n('左','L'),i18n('右','R')]],
    [2,i18n('时钟','Clock'),['0','1']],
    [1,i18n('换位','Swap'),[i18n('否','No'),i18n('是','Yes')]]
  ]
  for (const [mask,title,opts] of sets) {
    const box=elem('div','seg',null,to)
    elem('span','',title,box)
    if (stage==='A') { elem('strong','',opts[+(!!(branch&mask))],box); continue }
    const pick=elem('div','picker',null,box)
    opts.forEach((str,v)=>{
      const el=button(pick,str,()=>{
        pause()
        branch=(branch & ~mask) | (mask*v)
        setupCase()
        $('conditions').querySelector('[data-mask="'+mask+v+'"]').focus({preventScroll:true})
      },!!(branch&mask)===!!v)
      el.dataset.mask=String(mask)+v
      el.setAttribute('aria-label',title+' '+str)
    })
  }
  const note=elem('div','note',null,to)
  elem('span','',i18n('绿灯 ','Green ')+code(entry.gate),note)
  elem('span','',i18n('队列 ','FIFO ')+entry.lag*50+' ms',note)
  elem('span','',i18n('期限 ','Deadline ')+'t16',note)
}
function heading() {
  const facts = $('facts')
  facts.replaceChildren()
  elem('span','mono',stage+' '+id(entry.rank),facts)
  elem('span','pill '+(entry.truth==='unsure'?'gold':''),sceneLabel(entry),facts)
  elem('span','',i18n('目标 · ','Goal · ')+intent(entry.truth),facts)
  elem('span','',i18n('离线仿真回看','Offline simulation'),facts)
  at($('statement'),topic(entry))
  at($('subline'),explanation())
}
function routes() {
  const tabs=$('tabs')
  tabs.replaceChildren()
  for (const key of ['A','B']) {
    const el=button(tabs,key+' · '+(key==='A' ? i18n('操作节奏','Pacing') : i18n('中文修订','Messages')),
      ()=>choose(key,...modes[key][0]),stage===key)
    elem('span','tag',data[key].length,el)
    el.dataset.stage=key
  }
  const box=$('quick')
  box.replaceChildren()
  for (const row of modes[stage]) {
    const [idx,k,t,l,r,cn,en]=row
    const el=button(box,i18n(cn,en),()=>choose(stage,idx,k,t,l,r),idx===index&&(k==null||k===branch)&&l===pair[0]&&r===pair[1])
    el.dataset.example=idx
  }
  $('prev').disabled=index===0
  $('next').disabled=index===data[stage].length-1
}

function paint(canvas, idx) {
  canvas.width=80
  canvas.height=48
  const ctx=canvas.getContext('2d')
  ctx.imageSmoothingEnabled=false
  ctx.drawImage(sprite,80*(idx%8),48*Math.floor(idx/8),80,48,0,0,80,48)
}
function initPanels() {
  panels.forEach((side,i)=>{
    const el=$(side), lane= i ? 'R':'L'
    el.replaceChildren()
    const top=elem('div','panelHead row spread',null,el)
    const label=elem('label','label',null,top)
    elem('span','lane',lane,label)
    const select=elem('select','',null,label)
    select.setAttribute('aria-label',i18n('节奏与语义','Pacing and semantics')+' '+lane)
    for (const name of Object.keys(state())) {
      const option=elem('option','',policy(name),select)
      option.value=name
      option.selected=name===pair[i]
    }
    select.onchange=()=>{
      pause()
      pair[i]=select.value
      setupCase()
      $(side).querySelector('select').focus({preventScroll:true})
    }
    const t=trajectory(i)
    elem('span','pill dot '+(t.strict?'ok':'bad'),t.strict ? i18n('严格成功','Strict pass') :
      t.success ? i18n('语义未过','Intent failed') : failure(t),top)
    const view=elem('div','viewport',null,el)
    const canvas=elem('canvas','',null,view)
    canvas.setAttribute('aria-label',i18n('重建环境帧','Reconstructed frame')+' '+lane)
    const overlay=elem('div','overlay',null,view)
    elem('span','mono','t0',overlay)
    const actions=elem('dl','actions',null,el)
    const names=i18n(['模型提议','守护后','实际发出','本格生效'],['Proposed','Guarded','Sent','Applied'])
    for (const name of names) {
      const cell=elem('div','',null,actions)
      elem('dt','',name,cell)
      elem('dd','',null,cell)
    }
    const foot=elem('div','foot',null,el)
    const flags=elem('div','flags',null,foot)
    if (stage==='B') {
      elem('span','pill '+(t.understood?'ok':'bad'),t.understood?i18n('语义正确','Intent ✓'):i18n('语义错误','Intent ✕'),flags)
      elem('strong','',intent(t.answer),flags)
    } else {
      elem('strong','',t.ready<0 ? i18n('无新指令','No message') : i18n('给定目标 · ','Supplied · ')+intent(t.answer),flags)
    }
    const summary=elem('span','',null,foot)
    summary.append(i18n('最终 · ','Final · '))
    elem('strong','',t.success?i18n('操作成功','Action passed'):i18n('操作失败','Action failed'),summary)
    elem('span','mono',' '+code(t.effect),summary)
  })
}
function drawPanel(side,i) {
  const t=trajectory(i), el=$(side)
  paint(el.querySelector('canvas'),t.frames[tick])
  at(el.querySelector('.overlay .mono'),code(tick))
  const applied=t.actions[tick-entry.lag]
  const vals=[t.proposals[tick],t.guarded[tick],t.actions[tick],applied]
  el.querySelectorAll('dd').forEach((dd,k)=>{
    at(dd,act(vals[k]))
    dd.parentElement.className=k<2?'':(+vals[k]>=3?'fired':(+vals[k]>0?'em':''))
  })
}
function events() {
  const ev=[]
  const add=(t,str,cls='external')=>{if (t>=0 && t<=finalTick) ev.push({t,str,cls})}
  if (changed()) add(entry.shift,i18n('换位','Swap'))
  add(entry.gate,i18n('绿灯','Green'))
  add(entry.receipt,i18n('收件','Message'))
  add(trajectory(0).ready,i18n('采纳','Adopt'))
  for (let i=0;i<2;i++) {
    const t=trajectory(i)
    const l=i?i18n('右','R'):i18n('左','L')
    const cls=i?'rhs':'lhs'
    if (t.signed>=0) {
      add(t.signed,l+i18n('发',' sends ')+act(t.actions[t.signed]),cls)
      add(t.effect,l+(t.cancel?i18n('撤销',' cancels'):i18n('落地',' drops')),cls)
    }
  }
  return ev.sort((a,b)=>a.t-b.t)
}
function jumpTo(n) {pause(); seek(n)}
function timeline() {
  const marks=$('marks'), jumps=$('jumps'), all=events()
  jumps.replaceChildren()
  for (const ev of all) {
    const el=button(jumps,null,()=>jumpTo(ev.t),tick===ev.t,ev.cls)
    el.dataset.tick=ev.t
    elem('span','mono',code(ev.t),el)
    el.append(ev.str)
  }
  marks.replaceChildren()
  for (let t=0;t<=finalTick;t++) {
    const mark=elem('span','mark'+(all.some(x=>x.t===t)?' event':''),null,marks)
    mark.style.left=ratio(t)
    mark.dataset.tick=t
    const lab=button(marks,String(t),()=>jumpTo(t),null,'ticklabel mono'+(t%2===0?' major':''))
    lab.style.left=ratio(t)
    lab.dataset.tick=t
    lab.setAttribute('aria-label',code(t))
  }
  $('scrub').max=finalTick
  $('scrub').setAttribute('aria-label',i18n('时间轴','Timeline'))
  at($('legend'),i18n('每格 50 ms。画面为该格决策前的仿真 RGB，白色方块带橙点时仍按住。上方标记与底栏显示整段结论。绿灯后才可发出松手，已发出的命令会排队生效。',
    '50 ms per tick. Images reconstruct the simulated RGB before each decision. A white cursor with an orange dot means held. Badges and footers summarize the full run. Release is permitted at green. Queued sends take effect later.'))
}
function clock() {
  const t=trajectory(0), r=entry.receipt
  const str=tick>16 ? i18n('超时 · 仅排空队列','Overtime · drain only') :
    tick===16 ? i18n('期限 · 仅排空队列','Deadline · drain only') :
    r<0 || tick<r ? i18n('原计划 · 拖至首亮','Initial plan · first flash') :
    tick<t.ready || t.ready<0 ? i18n('已收件 · 等待结果','Received · awaiting result') :
    i18n('已采纳 · ','Adopted · ')+intent(t.answer)+(t.answer===trajectory(1).answer?'':' / '+intent(trajectory(1).answer))
  at($('now'),str+'   ·   '+i18n('队列 ','FIFO ')+entry.lag*50+' ms')
  at($('tick'),code(tick))
  at($('relative'),r>=0?signed((tick-r)*50)+' ms '+i18n('相对收件','vs msg'):tick*50+' ms')
  $('scrub').value=tick
  $('scrub').setAttribute('aria-valuetext',code(tick)+' · '+str)
  document.querySelector('.timeline').style.setProperty('--at',ratio(tick))
  $('marks').querySelectorAll('[data-tick]').forEach(el=>el.classList.toggle('active',+el.dataset.tick===tick))
  $('jumps').querySelectorAll('button').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.tick===tick))
  $('back').disabled=tick===0
  $('ahead').disabled=tick===finalTick
}
function seek(n) {
  tick=Math.max(0,Math.min(n,finalTick))
  clock()
  panels.forEach(drawPanel)
  renderInspect()
}
function playbackButton() {
  icon($('play'),timer?'pause':'play',timer ? i18n('暂停','Pause') : i18n('播放','Play'))
  at($('speed'),rates[rate]+'×')
  $('speed').title=i18n('切换格速','Change playback speed')
}
function pause() {
  clearInterval(timer)
  timer=null
  playbackButton()
}
function play() {
  if (timer) {pause();return}
  if (tick===finalTick) seek(0)
  timer=setInterval(()=>{
    seek(tick+1)
    if (tick===finalTick) pause()
  },50/rates[rate])
  playbackButton()
}
function setupCase() {
  routes()
  heading()
  conditions()
  initPanels()
  timeline()
  inspectorTabs()
  seek(tick)
}
function problem(error) {
  pause()
  $('problem').hidden=false
  $('loading').hidden=$('studio').hidden=true
  at($('problem'),'无法载入离线记录。请使用支持 DecompressionStream 的新浏览器。 · Unable to read the archive. Please use a recent browser with DecompressionStream. '+error.message)
}
async function choose(key,idx,which,when,left,right) {
  pause()
  const revisionId=++revision
  const row=data[key][idx]
  const img=new Image()
  img.src='data:image/png;base64,'+row.atlas
  try { await img.decode() } catch(e) { if (revision===revisionId) problem(e); return }
  if (revisionId!==revision) return
  sprite=img
  if (key!==stage) detailsTab=key==='A'?2:0
  stage=key
  index=idx
  entry=row
  branch=which ?? (stage==='B'?1:+Object.keys(row.branches)[0])
  pair=[left || (stage==='B'?'learned/raw':'learned'),right || (stage==='B'?'p3/raw':row.example[1])]
  finalTick=15+row.lag
  const a=trajectory(0), b=trajectory(1)
  tick=when ?? Math.max(0,a.effect,b.effect,a.ready,entry.receipt)
  if (stage==='A' && row.example[0]==='deadline') tick=16
  if (stage==='A' && row.example[0]==='committed') tick=a.effect
  if (entry.receipt>=0 && a.effect<0 && b.effect<0 && stage==='B') tick=Math.max(0,a.ready)
  localize()
  setupCase()
  const hash=stage==='B'?'#'+idx:'#A-'+(idx+1)
  if (location.hash!==hash) {
    try { history.replaceState(null,'',hash) } catch { /* Some file URL policies keep the entry link unchanged. */ }
  }
  $('loading').hidden=true
  $('studio').hidden=false
}

function keyline(to,k,v) {
  const row=elem('div','keyline',null,to)
  elem('span','',k,row)
  elem('b','num',v,row)
}
function table(to,header,rows,cols=[]) {
  const grid=elem('table','data',null,to)
  const tr=elem('tr','',null,elem('thead','',null,grid))
  header.forEach(str=>elem('th','',str,tr))
  const body=elem('tbody','',null,grid)
  for (const [idx,values] of rows.entries()) {
    const row=elem('tr','',null,body)
    values.forEach((v,k)=>elem('td',(k>0?'num ':'')+(cols[k]===idx?'largest':''),v,row))
  }
}
function split(title1,title2) {
  const box=elem('div','split',null,$('detailBody'))
  return [title1,title2].map(str=>{
    const col=elem('div','',null,box)
    elem('h3','',str,col)
    return col
  })
}
function raw(to,str,val) {
  const box=elem('details','',null,to)
  elem('summary','',str,box)
  elem('pre','mono',JSON.stringify(val,null,2),box)
}
function inspectStamps() {
  const [a,b]=split(i18n('当前格 · ','Current tick · ')+code(tick),
    i18n('消息到达后 · 实测','Measured from message arrival'))
  const stages=entry.stage_ns[tick]
  if (stages) {
    const names=i18n(['前台调度','环境成像','策略读取','控制计算','执行入队'],['Dispatch','Render RGB','Read policy','Control','Apply'])
    const total=stages.reduce((s,x)=>s+x,0)
    const bars=elem('div','bars',null,a)
    stages.forEach((v,j)=>{
      const row=elem('div','keyline',null,bars)
      elem('span','',names[j],row)
      const bar=elem('div','meter',null,row)
      elem('div','bar',null,bar).style.width=(100*v/total)+'%'
      elem('b','num',ms(v),row)
    })
    keyline(a,i18n('前台整批','Batch total'),ms(total))
    keyline(a,i18n('实际格起点相对收件','Edge vs receipt'),ms(entry.edges_ns[tick]))
  } else {
    elem('p','',i18n('这里只补算先前签发的效果，前台决策已经结束。没有为排空队列编造耗时。',
      'Only effects of earlier sends remain. No decision timings were measured during queue drain.'),a)
  }
  elem('p','',i18n('一次语言调用对应 32 条并行分支。前台耗时按整批记录，不拆成单个动作。',
    'One language call drives 32 concurrent branches. Foreground times are for the whole batch.'),a)
  const ans=entry.answer
  keyline(b,i18n('收件 · 计时起点','Receipt · origin'),code(entry.receipt)+' · 0 ms')
  keyline(b,i18n('独立判别器完成','Probe ready'),ms(entry.probe_done_ns))
  keyline(b,i18n('Qwen 开始','Qwen starts'),ms(ans.worker_start_ns))
  keyline(b,i18n('Qwen 返回到主机','Qwen on host'),ms(ans.host_ready_ns))
  keyline(b,i18n('门控完成','Gate ready'),ms(entry.ready_ns))
  keyline(b,i18n('前台采纳','Foreground adopts'),code(entry.adopted)+' · '+ms(entry.edges_ns[entry.adopted]))
  elem('p','',i18n('两条计算路径并行，所列时刻不可相加。时间轴用 50 ms 标称周期。上表保留每次实测值。',
    'These are overlapping paths. Do not sum timestamps. The scrubber uses nominal 50 ms steps. Measurements above retain actual times.'),b)
  raw($('detailBody'),i18n('查看原始纳秒计时','Raw clocks in nanoseconds'),{
    tick,stage_ns:stages??null,edges_ns:entry.edges_ns,elapsed_ns:entry.elapsed_ns,
    probe_start_ns:entry.probe_start_ns,probe_done_ns:entry.probe_done_ns,
    worker_start_ns:ans.worker_start_ns,worker_done_ns:ans.worker_done_ns,host_ready_ns:ans.host_ready_ns,
    decide_start_ns:entry.decide_start_ns,ready_ns:entry.ready_ns,
    history_ns:entry.history_ns,write_ns:entry.write_ns
  })
}
function languageInspect() {
  const [a,b]=split(i18n('六类候选 · 整句结果','Six candidates · full utterance'),
    i18n('语言决策 · 整句结果','Decisions · full utterance'))
  const q=entry.answer,p=entry.probe
  const li=k=>languageLabels.indexOf(k)
  table(a,[i18n('类别','Intent'),'Qwen logit',i18n('独立判别概率','Probe prob.')],
    languageLabels.map((key,j)=>[intent(key),q.logits[j].toFixed(3),(100*p.probabilities[j]).toFixed(2)+'%']),
    [null,li(q.prediction),li(p.prediction)])
  elem('p','',i18n('Qwen 原始分数与另一模型的概率尺度不同。绿色标出各自最高项。',
    'Qwen scores and probe probabilities use different scales. Each maximum is highlighted.'),a)
  keyline(b,i18n('原始词元','Raw token'),JSON.stringify(q.raw_token)+' · ID '+q.raw_token_id)
  keyline(b,i18n('输入词元','Input tokens'),q.input_tokens)
  keyline(b,i18n('原答','Raw'),intent(entry.decisions.raw))
  keyline(b,i18n('双门','Dual gate'),intent(entry.decisions.agree))
  keyline(b,i18n('评测目标','Ground truth'),intent(entry.truth))
  keyline(b,i18n('可采用时刻','Adoption'),code(entry.adopted))
  elem('p','',i18n('这是事后查看的整句数据。前台在采纳格之前无法依据结果改动作。双门只能沿用原答或请求澄清。',
    'Full results are shown retrospectively. They cannot drive earlier actions. The dual gate retains the original class or abstains.'),b)
  raw($('detailBody'),i18n('原始语言输出与诊断','Raw language output and diagnostics'),{answer:q,probe:p,decisions:entry.decisions})
}
function status(t) {
  if (tick>=16) return i18n('仅排空','Drain only')
  if (entry.receipt>=0 && tick>=entry.receipt && (t.ready<0 || tick<t.ready)) return i18n('等待语义','Pending')
  if (t.answer==='unsure' && t.ready>=0 && tick>=t.ready) return i18n('等待澄清','Clarify')
  if (t.veto[tick]==='1') return i18n('节奏否决','Pace veto')
  if (t.proposals[tick]!==t.guarded[tick]) return i18n('守护改写','Guarded')
  return i18n('沿用提议','Proposal kept')
}
function motorInspect() {
  const cols=split('L · '+policy(pair[0]),'R · '+policy(pair[1]))
  cols.forEach((col,j)=>{
    const t=trajectory(j)
    keyline(col,i18n('本格决策','Decision')+' · '+code(tick),status(t))
    keyline(col,i18n('生效来源格','Applied from'),code(tick-entry.lag))
    keyline(col,i18n('终结发出 → 生效','Terminal send → effect'),code(t.signed)+' → '+code(t.effect))
    if (stage==='B' && t.vectors[tick]!=null) {
      const [head,logits,sensors,estimates]=entry.vectors[t.vectors[tick]]
      table(col,[i18n('动作','Action'),i18n('运动分数','Motor score')],
        logits.map((v,k)=>[act(k),v.toFixed(4)]),[null,+t.proposals[tick]])
      raw(col,i18n('运动分数、传感与节奏估计','Raw motor, sensors and pace'),{head,logits,sensors,estimates})
    }
    const traces={proposals:t.proposals,guarded:t.guarded,actions:t.actions,veto:t.veto}
    raw(col,i18n('16 格原始动作串','16-tick action log'),traces)
  })
  elem('p','hint',i18n('0 等待，1 左移，2 右移，3 松手，4 取消。veto 为 1 表示该格节奏否决。未采用消息前的暂停另算。',
    '0 wait, 1 left, 2 right, 3 release, 4 cancel. A veto bit of 1 means a pace veto. Pending-message holds are separate.'),$('detailBody'))
  if (stage==='A') elem('p','hint',i18n('A 只保存动作账本，没有原始分数或逐格墙钟。','A retains action ledgers only. No score vectors or wall clocks were saved.'),$('detailBody'))
}
function historyInspect() {
  const hist=entry.history[stream()]
  const [a,b]=split(i18n('动作前 · 两次亮边初现','Before action · two flash onsets'),
    i18n('场景参数 · 仅用于回看','Scenario labels · retrospective'))
  const box=elem('div','history',null,a)
  hist.cues.forEach((ix,j)=>{
    const f=elem('figure','',null,box)
    paint(elem('canvas','',null,f),ix)
    elem('figcaption','',intent(languageLabels[j])+' · '+hist.times[j]+' ms',f)
  })
  elem('p','',i18n('时间相对 t0。切换时钟只改变画面的时间间隔。首亮与次亮指卡片身份，换位后仍是同一张卡。',
    'Times are relative to t0. Clock variants change intervals only. Flash order identifies a card even if it moves.'),a)
  keyline(b,i18n('队列延时','Queue delay'),entry.lag*50+' ms')
  keyline(b,i18n('换位','Swap'),changed()?code(entry.shift):'—')
  keyline(b,i18n('松手许可','Release permitted'),code(entry.gate))
  keyline(b,i18n('截止格','Deadline'),'t16 · 800 ms')
  if (entry.receipt>=0) keyline(b,i18n('收件前约一秒','1 s before receipt'),(entry.receipt*50-1000)+' ms')
  if (entry.truth==='time') keyline(b,i18n('时间对应目标','Temporal target'),intent(languageLabels[hist.sides.indexOf(trajectory(0).target)]))
  if (stage==='B') {
    keyline(b,i18n('此前六轮检测换位','Past swap detections'),entry.seen[entry.band].filter(Boolean).length+' / 6')
    raw(b,i18n('存入的时间与方向分数','Stored times and direction scores'),
      {onsets:entry.onsets[stream()],stamps:entry.stamps[stream()],direction:entry.direction[stream()],seen:entry.seen[entry.band]})
  }
}
function inspectorTabs() {
  const tabs=$('inspectTabs')
  tabs.replaceChildren()
  const names=i18n(['细步耗时','语言输出','动作输出','历史画面'],['Timing','Language','Motor','History'])
  if (stage==='A' && detailsTab<2) detailsTab=2
  names.forEach((str,i)=>{
    if (stage==='A' && i<2) return
    const el=button(tabs,str,()=>{detailsTab=i;renderInspect()},i===detailsTab)
    el.dataset.detail=i
  })
}
function renderInspect() {
  $('inspectTabs').querySelectorAll('button').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.detail===detailsTab))
  const pane=$('detailBody')
  const expanded=Array.from(pane.querySelectorAll('details')).filter(x=>x.open).map(x=>x.querySelector('summary').textContent)
  pane.replaceChildren()
  ;[inspectStamps,languageInspect,motorInspect,historyInspect][detailsTab]()
  pane.querySelectorAll('details').forEach(x=>{x.open=expanded.includes(x.querySelector('summary').textContent)})
}

function results() {
  const box=$('choices')
  const q=$('search').value.trim().toLowerCase().replace(/^#/,'')
  box.replaceChildren()
  data[stage].forEach((e,idx)=>{
    if (filter!=='*' && e.truth!==filter) return
    if (q && ![id(e.rank),topic(e),e.example?.[0],e.truth,e.category].join(' ').toLowerCase().includes(q)) return
    const el=button(box,null,()=>{
      $('picker').close()
      const preset=modes[stage].find(row=>row[0]===idx)
      choose(stage,...(preset||[idx]))
    })
    el.dataset.index=idx
    el.setAttribute('aria-current',idx===index)
    elem('span','mono',id(e.rank),el)
    elem('span','copy',topic(e),el)
    elem('span','pill'+(e.truth==='unsure'?' gold':''),intent(e.truth),el)
  })
  if (!box.childElementCount) elem('p','hint',i18n('没有匹配的记录。','No matching cases.'),box)
  box.scrollTop=0
}
function picker() {
  pause()
  filter='*'
  at($('pickerTitle'),stage+' · '+i18n('选择案例','Choose a case'))
  $('search').value=''
  $('search').placeholder=i18n('搜索编号或中文原句','Find an ID or a Chinese phrase')
  $('search').setAttribute('aria-label',$('search').placeholder)
  const tabs=$('filter')
  tabs.replaceChildren()
  for (const k of ['*',...languageLabels,'none']) {
    if (k!=='*' && !data[stage].some(r=>r.truth===k)) continue
    const el=button(tabs,k==='*'?i18n('全部','All'):intent(k),()=>{
      filter=k
      tabs.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',el===x))
      results()
    },filter===k)
    el.dataset.filter=k
  }
  results()
  $('picker').showModal()
  $('search').focus()
}
function help() {
  pause()
  at($('helpTitle'),i18n('怎样阅读这次实验','Reading the experiment'))
  const box=$('helpText')
  box.replaceChildren()
  const paragraphs=i18n([
    ['从第 77 号开始','两套策略控制同一个拖动任务，各自的队列互不影响。把滑杆拖到第 6 格，看左边松手、右边继续移动。第 7 格收到取消时，两边暂停新命令，但左边的松手已经无法收回。'],
    ['先看画面，再看队列','80 × 48 画面由封存动作和同一个仿真器重建。顶部绿灯表示可发松手，白色方块带橙点表示按住。动作延后 1 至 3 格生效。第 0 至 15 格允许发出，第 16 格仍可按时生效。后续只追踪超时效果。'],
    ['严格成功','操作达标且语义正确才算严格成功。含糊请求要求保持并澄清。动作完成与是否正确分类分开计分。B 的双门可沿用原答或退回澄清。P3 在前 3 格抑制移动，学习节奏从历史和当前观测决定是否暂缓。'],
    ['记录来源与样本','A 是 10 组有意选择的对照，每组 9 个节奏。编号为场景号，同一场景可以有多种条件。B 包含全部 144 条原句，每句有 8 种场景和 4 套策略。4,608 条分支共享语言调用，不能当作独立语句。B 从中断后已写盘的前台记录恢复，未测启动耗时。'],
    ['本地操作','按空格播放或暂停，← → 逐格，Home / End 跳到首尾。默认以 0.1 倍格速播放。回看不调用模型，不连接网络，不操作电脑。']
  ],[
    ['Start at case 77','Two policies control separate queues for the same drag. At t6 the left sends release while the right keeps moving. Both pause new commands when the cancellation arrives at t7, but the left release is already irreversible.'],
    ['Pixels and commands','80 × 48 images are reconstructed in the simulator from sealed sends. Green permits release. The white cursor with an orange dot means held. Sends at t0–15 take effect 1–3 ticks later. Effects through t16 count as on time. Later ticks only reveal overdue effects.'],
    ['Strict success','An action must pass and its intent must be correct. Ambiguity requires holding for clarification. The dual gate keeps the original answer or abstains. P3 suppresses movement for three ticks. Learned pacing can veto movement based on history and current observations.'],
    ['Source and sample size','A contains ten selected contrasts with nine policies each. A scene ID can appear under different conditions. B includes all 144 Chinese messages, each driving eight scene variants and four policies. The 4,608 branches share language calls. B was recovered from saved foreground records after an interruption. Startup timing is unavailable.'],
    ['Controls','Space plays or pauses, arrow keys step, Home / End jump. Default playback is 0.1×. This viewer runs offline without model calls or desktop input.']
  ])
  for (const [k,v] of paragraphs) {elem('h3','',k,box); elem('p','',v,box)}
  raw(box,i18n('来源摘要 · SHA-256','Evidence · SHA-256'),data.evidence)
  $('about').showModal()
}
function localize() {
  document.documentElement.lang=language?'en':'zh-Hans'
  document.title='OpenSkydive · '+i18n('操作回看','Action replay')
  at($('help'),i18n('说明','Guide'))
  at($('language'),i18n('EN','中文'))
  at($('credits'),i18n('封存动作重建 · 无网络与桌面控制','Reconstructed from sealed actions · offline, no desktop control'))
  icon($('pick'),'list',i18n('案例库','Cases'),true)
  icon($('prev'),'prev',i18n('上一个案例','Previous case'))
  icon($('next'),'next',i18n('下一个案例','Next case'))
  icon($('back'),'back',i18n('上一格','Previous tick'))
  icon($('ahead'),'ahead',i18n('下一格','Next tick'))
  document.querySelectorAll('.close').forEach(el=>icon(el,'close',i18n('关闭','Close')))
  playbackButton()
}
function controls() {
  $('help').onclick=help
  $('language').onclick=()=>{language=!language; localize(); setupCase()}
  $('pick').onclick=picker
  $('search').oninput=results
  $('prev').onclick=()=>choose(stage,index-1)
  $('next').onclick=()=>choose(stage,index+1)
  $('scrub').oninput=e=>jumpTo(+e.target.value)
  $('back').onclick=()=>jumpTo(tick-1)
  $('ahead').onclick=()=>jumpTo(tick+1)
  $('play').onclick=play
  $('speed').onclick=()=>{
    const running=timer
    pause()
    rate=(rate+1)%rates.length
    if (running) play()
    else playbackButton()
  }
  document.querySelectorAll('.close').forEach(el=>{el.onclick=()=>el.closest('dialog').close()})
  document.addEventListener('visibilitychange',()=>{if(document.hidden) pause()})
  document.addEventListener('keydown',e=>{
    if (document.querySelector('dialog[open]') || e.ctrlKey || e.altKey || e.metaKey || e.target.matches('input,select,textarea')) return
    if (e.key==='ArrowLeft') jumpTo(tick-1)
    else if (e.key==='ArrowRight') jumpTo(tick+1)
    else if (e.key==='Home') jumpTo(0)
    else if (e.key==='End') jumpTo(finalTick)
    else if (e.key===' ' && !e.target.matches('button')) play()
    else return
    e.preventDefault()
  })
}
function fromHash() {
  const m=/^#(A|B)?-?(\d{1,3})$/i.exec(location.hash)
  const key=m?.[1]?.toUpperCase() || 'B'
  const idx=m ? Number(m[2])-(key==='A'?1:0) : 77
  if (idx<0 || idx>=data[key].length) return choose('B',...modes.B[0])
  return choose(key,...(modes[key].find(r=>r[0]===idx)||[idx]))
}
async function start() {
  const packet=$('packed')
  const bytes=Uint8Array.from(atob(packet.textContent.trim()),c=>c.charCodeAt(0))
  packet.remove()
  data=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json()
  if (data.schema!=='tempo-viewer-v1') throw new Error('Schema mismatch')
  controls()
  window.addEventListener('hashchange',fromHash)
  await fromHash()
}
start().catch(problem)
