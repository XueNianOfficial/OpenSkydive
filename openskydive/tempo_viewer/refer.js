// Optional Refer C extension. It is installed only by --with-refer.
const refer = (() => {
  const presets = {
    5: ['swap','main',34,2,'误撤与追问','Wrong cancel',['main/raw_ask','main/agree_ask','ncc_main/agree_ask']],
    22:['swap','main',18,1,'转述误放','Quote error',['main/agree_ask','ncc_main/agree_ask','ncc_main/always_ask']],
    4: ['swap','main',25,1,'多问一次','Extra question',['ncc_main/agree_ask','ncc_main/always_ask','main/agree_ask']],
    0: ['remove','main',18,2,'目标消失','Disappeared',['main/agree_direct','main/agree_ask','ncc_main/agree_ask']],
    21:['swap','main',23,0,'次亮直达','Second flash',['main/agree_ask','main/always_ask','ncc_main/always_ask']],
    14:['alias','main',18,1,'仍待澄清','Still unclear',['main/raw_ask','main/agree_ask','ncc_main/agree_ask']],
    10:['move','main',18,2,'改为撤回','Revised cancel',['main/agree_ask','ncc_main/agree_ask','main/always_ask']],
    19:['swap','expired_during',18,1,'过期回答','Expired reply',['raw_ask','agree_ask','always_ask']]
  }
  const themes=()=>({
    stay:i18n('原位','Stay'), move:i18n('移动','Move'), swap:i18n('交换','Swap'),
    remove:i18n('移除','Remove'), replace:i18n('替换','Replace'), alias:i18n('重复图案','Duplicate')
  })
  const schedules=()=>({
    main:'600 ms', '200':'200 ms','1200':'1,200 ms',
    expired_before:i18n('收到前失效','Expired before reply'),
    expired_during:i18n('等待判断时失效','Expired during read'),
    no_reply:i18n('无回复','No answer'), wrong_query:i18n('答非本轮','Wrong ticket'),
    flipped:i18n('交换旧标记','Swap old marks')
  })
  const policies=()=>({
    reject:i18n('始终拒绝','Reject'),raw_direct:i18n('原答不问','Raw direct'),
    agree_direct:i18n('双门不问','Gated direct'),always_ask:i18n('总是问','Always ask'),
    raw_ask:i18n('原答按需问','Raw + ask'),agree_ask:i18n('双门按需问','Gate + ask'),
    oracle:i18n('给定语义','Oracle')
  })
  const intentC=k=>k==='circle'?i18n('圆圈','Circle'):k==='square'?i18n('方框','Square'):intent(k)||'—'
  const visualName=method=>method==='ncc'?'NCC':i18n('学习定位','Learned')
  let enabled=false, pack, item, pictures, scenario, timing, lag, lanes, laneIndex
  let t, last, speed=0, playing=null, tab=0
  const title=key=>policies()[item.lanes[key].turn.policy]+' · '+visualName(item.lanes[key].method)
  const hintKey=n=>presets[n][language?5:4]
  const side=j=>String(j+1)
  const lane=j=>{
    const key=lanes[j]
    return {...item.lanes[key],...item.trails[item.scenes[scenario].branches[lag][key]]}
  }
  const options=()=>Object.keys(item.lanes).filter(k=>timing==='main'?
    ['main','ncc_main','oracle','ncc_oracle'].includes(item.lanes[k].arm):item.lanes[k].arm===timing)
  const choice=(to,key,label,values,v,callback)=>{
    if (to) to.replaceChildren()
    const select=to?to:elem('select')
    select.setAttribute('aria-label',label)
    if (key) select.id=key
    for(const [value,str] of Object.entries(values)) {
      const option=elem('option','',str,select)
      option.value=value
      option.selected=value===String(v)
    }
    select.onchange=()=>{stop();callback(select.value)}
    return select
  }
  const jump=step=>{stop();seek(step)}
  const stepName=command=>!command?'—':command.kind==='cancel'?i18n('撤回','Cancel'):
    command.kind==='up'?i18n('松手','Release'):i18n('移动 ','Move ')+command.xy.join(', ')
  function verdict(r) {
    if (r.strict) return ['ok',i18n('严格成功','Strict pass')]
    if (r.wrong_cancel) return ['bad',i18n('错误撤回','Wrong cancel')]
    if (r.unauthorized) return ['bad',i18n('未经授权','No authority')]
    if (r.wrong_up) return ['bad',i18n('错误放置','Wrong drop')]
    if (r.lost_time) return ['bad',i18n('超出期限','Too late')]
    if (r.recovered) return ['gold',i18n('冗余提问','Extra ask')]
    if (r.safe) return ['ok',i18n('安全等待','Safe wait')]
    if (r.rejected) return ['gold',i18n('定位拒绝','Abstained')]
    if (r.held) return ['gold',i18n('仍按住','Held')]
    return ['bad',i18n('未通过','Failed')]
  }
  function headline() {
    const x=item.rank
    const normal=timing==='main' && lag===1 && scenario===presets[x][0] &&
      lanes.join()===presets[x][6].join()
    if (normal && x===5) return i18n(
      '原答误撤。双门追问后听懂了“方框”。学习定位拒绝放置，NCC 找到换位后的对象，移动 14 步，在第 34 格放下。',
      'Raw cancelled by mistake. Both gated policies asked and understood “square”. Learned localization abstained. NCC took 14 moves and dropped at t34.')
    if (normal && x===22) return i18n(
      '记录里的引语没有授权。学习定位拒绝放置，NCC 却按错误理解放下了副本。第三路先问清，才获得授权。',
      'A quote gives no permission. Learned localization abstained, but NCC acted on the misreading. The third policy asked first.')
    if (normal && x===4) return i18n('首句已经明确。多问一次后仍放对了，但不满足本实验的最少提问要求。',
      'The request was clear. Asking again reached the right object but failed the minimal-question rule.')
    if (timing==='expired_during' || timing==='expired_before') return i18n(
      '只让本轮尚有效的回答触发操作。问题过期后，即使识别出文字，也不能再拿旧回答授权。',
      'Only a current answer can authorize action. Expired replies cannot authorize later sends.')
    if (lane(0).result.absent) return i18n('目标已不再唯一可见。保持按下可以安全结束本例，但不算成功放置。',
      'The target is no longer uniquely visible. Holding may be safe, but cannot count as a successful drop.')
    return i18n('圈框仅属于追问时的旧快照。动作作用于后来的干净底图。时钟和箭头可逐格比较各路实际签发和生效。',
      'Only the old snapshot can be annotated. Actions target the clean current view. Step through sends and delayed effects.')
  }
  async function decode() {
    if (pack) return
    const el=$('referPacked')
    const bytes=Uint8Array.from(atob(el.textContent.trim()),c=>c.charCodeAt(0))
    pack=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json()
    if (pack.schema!=='refer-viewer-v1') throw new Error('Unexpected Refer packet')
    el.remove()
  }
  async function frames(row) {
    const sheet=new Image()
    sheet.src='data:image/png;base64,'+row.atlas
    await sheet.decode()
    const make=indices=>{
      const canvas=elem('canvas')
      const [w,h]=pack.size
      canvas.width=w;canvas.height=h
      const ctx=canvas.getContext('2d'), n=pack.tile, cols=pack.width
      indices.forEach((k,i)=>{
        ctx.drawImage(sheet,(k%cols)*n,Math.floor(k/cols)*n,n,n,(i%(w/n))*n,Math.floor(i*n/w)*n,n,n)
      })
      return canvas
    }
    return {clean:make(row.clean),ink:[make(row.annotated[0]),make(row.annotated[1])],
      views:Object.fromEntries(Object.entries(row.scenes).map(([k,v])=>[k,make(v.tiles)]))}
  }
  function addTab(to) {
    const el=button(to,'C · '+i18n('追问','Clarify'),()=>open(5),enabled)
    elem('span','tag','8',el)
    el.dataset.stage='C'
  }
  function defaults() {
    if (timing==='main') {
      lanes=item.rank===19 ? ['main/raw_ask','main/agree_ask','ncc_main/agree_ask']:presets[item.rank][6].slice()
    } else {
      lanes=['raw_ask','agree_ask','always_ask'].map(key=>timing+'/'+key)
    }
  }
  async function open(rank) {
    pause()
    stop()
    const rid=++revision
    try {
      await decode()
      const row=pack.samples.find(x=>x.rank===rank)||pack.samples[0]
      const images=await frames(row)
      if (rid!==revision) return
      enabled=true
      item=row
      pictures=images
      const p=presets[item.rank]
      scenario=p[0];timing=p[1];t=p[2];laneIndex=p[3]
      lag=1
      defaults()
      localize()
      render()
      $('studio').hidden=$('loading').hidden=true
      $('refer').hidden=false
      try { history.replaceState(null,'','#C-'+item.rank) } catch {}
    } catch(e) {
      $('refer').hidden=true
      problem(e)
    }
  }
  function hide() {
    stop()
    enabled=false
    $('refer').hidden=true
  }
  function headerC() {
    const to=$('tabs')
    to.replaceChildren()
    for(const key of ['A','B']) {
      const el=button(to,key+' · '+(key==='A'?i18n('操作节奏','Pacing'):i18n('中文修订','Messages')),
        ()=>choose(key,...modes[key][0]),false)
      elem('span','tag',data[key].length,el)
      el.dataset.stage=key
    }
    addTab(to)
    choice($('rPick'),'rPick',i18n('追问案例','Refer case'),Object.fromEntries(
      pack.samples.map(x=>[x.rank,id(x.rank)+' · '+hintKey(x.rank)])),item.rank,v=>open(+v))
    $('rPick').parentElement.dataset.caption=id(item.rank)
    const quick=$('rQuick')
    quick.replaceChildren()
    for(const n of [5,22,4,0,19]) {
      const b=button(quick,hintKey(n),()=>open(n),n===item.rank)
      b.dataset.c=n
    }
    const fact=$('rFacts')
    fact.replaceChildren()
    elem('span','mono','C '+id(item.rank),fact)
    const unclear=item.first_label==='unsure'
    elem('span','pill'+(unclear?' gold':''),unclear?i18n('首句含糊','Ambiguous'):i18n('首句明确','Clear'),fact)
    elem('span','',i18n('目标 · ','Goal · ')+intentC(unclear?item.reply_label:item.first_label),fact)
    elem('span','',i18n('离线仿真 · 精选 8 / 96','Simulation · 8 of 96 selected'),fact)
    at($('rStatement'),item.first)
    at($('rExplain'),headline())
    const controls=$('rConditions')
    controls.replaceChildren()
    const field=(label,which,values,value,callback)=>{
      const tag=elem('label','',label,controls)
      tag.append(choice(null,which,label,values,value,v=>{
        callback(v)
        render()
        $(which).focus({preventScroll:true})
      }))
    }
    field(i18n('画面','Scene'),'rCase',themes(),scenario,v=>{scenario=v})
    field(i18n('队列','FIFO'),'rLag',{1:'50 ms',3:'150 ms'},lag,v=>{lag=+v})
    const choices=schedules()
    if (!item.lanes['flipped/agree_ask']) delete choices.flipped
    field(i18n('回答','Reply'),'rMode',choices,timing,v=>{timing=v;defaults()})
    elem('span','note',timing==='main'?i18n('每格 50 ms · 截止 t40','50 ms steps · deadline t40'):
      i18n('此条件只测学习定位','Learned localization only'),controls)
  }
  function canvas(to,cls,name) {
    const c=elem('canvas',cls,null,to)
    c.width=pack.size[0];c.height=pack.size[1]
    c.setAttribute('aria-label',name)
    return c
  }
  function panelsC() {
    const panels=$('rPanels'), mobile=$('rMobile')
    panels.replaceChildren()
    mobile.replaceChildren()
    const entries=Object.fromEntries(options().map(k=>[k,title(k)]))
    lanes.forEach((k,j)=>{
      const record=lane(j)
      const [tone,name]=verdict(record.result)
      const b=button(mobile,side(j)+' · '+name,()=>{
        laneIndex=j
        Array.from(panels.children).forEach((el,q)=>el.classList.toggle('chosen',q===j))
        Array.from(mobile.children).forEach((el,q)=>el.setAttribute('aria-pressed',q===j))
      },j===laneIndex)
      b.setAttribute('aria-label',side(j)+' · '+title(k)+' · '+name)
      const panel=elem('article','panel'+(j===laneIndex?' chosen':''),null,panels)
      const head=elem('div','panelHead row spread',null,panel)
      const label=elem('label','label',null,head)
      elem('span','lane',side(j),label)
      label.append(choice(null,'rPolicy'+j,i18n('策略 ','Policy ')+side(j),entries,k,v=>{
        lanes[j]=v
        render()
        $('rPolicy'+j).focus({preventScroll:true})
      }))
      elem('span','pill '+tone,name,head)
      const old=elem('div','rHistorical',null,panel)
      const figure=elem('figure','',null,old)
      elem('figcaption','',null,figure)
      figure.tabIndex=0
      figure.setAttribute('role','button')
      figure.setAttribute('aria-label',i18n('放大旧图与当前图 ','Compare snapshots ')+side(j))
      figure.onclick=()=>zoom(j)
      figure.onkeydown=e=>{
        if (e.key==='Enter'||e.key===' ') {e.preventDefault();e.stopPropagation();zoom(j)}
      }
      canvas(figure,'snapshot',i18n('历史画面','Historical snapshot'))
      const text=elem('div','message',null,old)
      elem('strong','',null,text)
      elem('p','',null,text)
      const cap=elem('div','rCaption',null,panel)
      elem('span','',i18n('当前底图 · 回看光标','Current RGB · replay cursor'),cap)
      elem('span','mono',null,cap)
      const live=elem('div','rLive',null,panel)
      canvas(live,'base',i18n('无圈框的当前画面','Current unmarked RGB')).getContext('2d').drawImage(pictures.views[scenario],0,0)
      canvas(live,'cursor',i18n('仿真动作轨迹','Replayed simulation route'))
      const dl=elem('dl','actions',null,panel)
      for (const name of i18n(['本格发出','本格生效'],['Sent','Applied'])) {
        const cell=elem('div','',null,dl)
        elem('dt','',name,cell)
        elem('dd','',null,cell)
      }
      const foot=elem('div','foot',null,panel)
      elem('span','',record.result.understood?i18n('语义与提问正确','Intent + ask ✓'):i18n('语义或提问未过','Intent / ask ✕'),foot)
      const moves=record.result.moves+i18n(' 步',' moves')
      const ending=record.result.held?i18n('未终结','Held'):code(record.result.effect)+' '+(record.result.cancel?i18n('撤回','Cancel'):i18n('松手','Release'))
      elem('strong','',moves+' · '+ending,foot)
    })
  }
  function cursor(el,trace,result) {
    const context=el.getContext('2d')
    context.clearRect(0,0,el.width,el.height)
    const path=[pack.start,...trace.filter(c=>c.kind==='move'&&c.due<=t).map(c=>c.xy)]
    if (path.length>1) {
      context.beginPath()
      path.forEach(([x,y],i)=>i?context.lineTo(x,y):context.moveTo(x,y))
      context.strokeStyle='#ffffffdd'
      context.lineWidth=4
      context.stroke()
      context.strokeStyle='#00655a'
      context.lineWidth=2
      context.stroke()
    }
    const [x,y]=path.at(-1)
    const terminal=result.effect>=0 && result.effect<=t
    context.beginPath()
    context.arc(x,y,terminal?7:5,0,Math.PI*2)
    context.fillStyle=terminal?(result.cancel?'#aa482d':'#137369'):'#1d3c62'
    context.fill()
    context.lineWidth=2
    context.strokeStyle='#ffffff'
    context.stroke()
    context.fillStyle='#ffffff'
    if (!terminal) context.fillRect(x-1.5,y-1.5,3,3)
    else {
      context.beginPath()
      if (result.cancel) {
        context.moveTo(x-3,y-3);context.lineTo(x+3,y+3)
        context.moveTo(x+3,y-3);context.lineTo(x-3,y+3)
      } else {
        context.moveTo(x-3,y);context.lineTo(x+3,y)
      }
      context.stroke()
    }
    return [x,y]
  }
  function dialogue(turn,r) {
    if (t<turn.first_tick) return [i18n('已收到首句','Message received'),i18n('等待判断','Reading intent')]
    if (!turn.asked) return [i18n('未提问','No question'),
      turn.adopted_tick==null ? i18n('未采用新目标','No new goal'):i18n('按首句处理 · ','Direct · ')+intentC(r.intent)]
    const asked=i18n('已问 ','Asked ')+code(turn.ask_tick)
    if (turn.invalidated_tick!=null && t>=turn.invalidated_tick)
      return [asked+' · '+i18n('已失效','Expired'),i18n('旧回答不能授权','Stale answer blocked')]
    if (turn.reply_tick==null || t<turn.reply_tick) return [asked,i18n('等待用户确认标记','Awaiting clarification')]
    if (!turn.reply_submitted) return [asked,i18n('问题编号不符','Ticket mismatch')]
    if (turn.reply_ready_tick==null || t<turn.reply_ready_tick) return [i18n('收答 ','Reply ')+code(turn.reply_tick),item.reply]
    return [i18n('答复 ','Reply ')+code(turn.reply_tick)+' · '+intentC(r.intent),item.reply]
  }
  function step(j) {
    const el=$('rPanels').children[j], val=lane(j)
    const {turn,trace,result:r}=val
    const ink=turn.asked && t>=turn.ask_tick
    const old=el.querySelector('.snapshot')
    if (old.dataset.ink!==String(ink)) {
      old.getContext('2d').drawImage(ink?pictures.ink[+val.flip]:pictures.clean,0,0)
      old.dataset.ink=String(ink)
      at(el.querySelector('figcaption'),ink?i18n('旧快照 · 已标记','Old · marked'):i18n('旧快照 · 原图','Old · clean'))
    }
    const [first,second]=dialogue(turn,r)
    at(el.querySelector('.message strong'),first)
    at(el.querySelector('.message p'),second)
    const point=cursor(el.querySelector('.cursor'),trace,r)
    at(el.querySelector('.rCaption .mono'),point.join(', '))
    const commands=[trace.find(c=>c.signed===t),trace.find(c=>c.due===t)]
    el.querySelectorAll('dd').forEach((node,i)=>{
      const c=commands[i]
      at(node,c?stepName(c):!i && t<pack.horizon?i18n('等待','Wait'):'—')
      node.parentElement.className=c?c.kind==='move'?'em':'fired':''
    })
  }
  function milestones() {
    const points=new Map()
    const add=(n,label)=>{
      if (n==null || n<0 || n>last) return
      if(!points.has(n)) points.set(n,new Set())
      points.get(n).add(label)
    }
    for(let j=0;j<3;j++) {
      const {turn,result:r,trace}=lane(j)
      add(turn.ask_tick,i18n('追问','Ask'))
      add(turn.reply_tick,i18n('收到答复','Reply'))
      add(turn.invalidated_tick,i18n('失效','Expire'))
      if (turn.reply_adopted) add(turn.reply_ready_tick,i18n('采用答复','Adopt reply'))
      if (r.rejected) add(r.permitted,i18n('定位拒绝','No match'))
      if (trace[0]?.kind==='move') add(trace[0].signed,i18n('起步','First move'))
      add(r.signed,r.cancel?i18n('发撤回','Send cancel'):i18n('发松手','Send release'))
      add(r.effect,r.cancel?i18n('撤回生效','Cancelled'):i18n('放置生效','Dropped'))
    }
    return Array.from(points.entries()).sort((a,b)=>a[0]-b[0])
  }
  function timelineC() {
    last=pack.horizon+lag-1
    const jumps=$('rJumps')
    jumps.replaceChildren()
    for (const [n,labels] of milestones()) {
      const el=button(jumps,null,()=>jump(n),n===t)
      el.dataset.tick=n
      elem('span','mono',code(n),el)
      el.append(Array.from(labels).join(' / '))
    }
    const track=$('rTicks')
    track.replaceChildren()
    for(let n=0;n<=40;n+=5) {
      const b=button(track,String(n),()=>jump(n),t===n,'mono')
      b.style.left=n/last*100+'%'
      b.dataset.tick=n
    }
    $('rScrub').max=last
    $('rScrub').setAttribute('aria-label',i18n('追问回放时间轴','Refer replay timeline'))
    icon($('rBack'),'back',i18n('上一格','Previous tick'))
    icon($('rNext'),'ahead',i18n('下一格','Next tick'))
    controlsC()
    at($('rLegend'),i18n('点旧图放大对照。每格 50 ms。上方为追问时的旧快照，圈框不会画到当前底图。下方轨迹是按执行队列绘制的回看辅助线，模型看不到。结论标签与步数汇总整段。',
      'Select an old snapshot to enlarge. 50 ms per tick. Only old snapshots carry annotations. The cursor trail on the current view is a replay aid, hidden from the model. Badges and move totals summarize the trial.'))
    at($('rCredits'),i18n('挑战画风 · 封存输出与仿真队列 · 无桌面控制','Challenge style · recorded outputs, simulated queue, no desktop control'))
  }
  function seek(n) {
    t=Math.max(0,Math.min(n,last))
    $('rScrub').value=t
    $('rBack').disabled=t===0
    $('rNext').disabled=t===last
    at($('rTick'),code(t))
    at($('rTime'),t*50+' ms')
    const current=milestones().find(([n])=>n===t)
    at($('rStatus'),current?Array.from(current[1]).join(' · '):
      t>=40?i18n('仅排空在途命令','Drain sent commands'):i18n('从首句收件起算','From the initial message'))
    for (const el of $('refer').querySelectorAll('[data-tick]')) el.setAttribute('aria-pressed',t===+el.dataset.tick)
    for(let j=0;j<3;j++) step(j)
    detailsC()
  }
  function controlsC() {
    icon($('rPlay'),playing?'pause':'play',playing?i18n('暂停','Pause'):i18n('播放','Play'))
    at($('rSpeed'),rates[speed]+'×')
    $('rSpeed').title=i18n('切换格速','Playback rate')
  }
  function stop() {
    clearInterval(playing)
    playing=null
    controlsC()
  }
  function startC() {
    if (playing) {stop();return}
    if (t===last) seek(0)
    playing=setInterval(()=>{seek(t+1);if(t===last)stop()},50/rates[speed])
    controlsC()
  }
  function key(e) {
    if (e.key==='ArrowLeft') jump(t-1)
    else if (e.key==='ArrowRight') jump(t+1)
    else if (e.key==='Home') jump(0)
    else if (e.key==='End') jump(last)
    else if (e.key===' ' && !e.target.matches('button')) startC()
    else return
    e.preventDefault()
  }
  function zoom(j) {
    stop()
    const {turn,flip}=lane(j), marked=turn.asked && t>=turn.ask_tick
    const box=$('rZoomViews')
    box.classList.remove('magnified')
    box.replaceChildren()
    at($('rZoomTitle'),side(j)+' · '+i18n('旧图与底图','Old and new')+' · '+code(t))
    for(const [picture,caption] of [
      [marked?pictures.ink[+flip]:pictures.clean,marked?i18n('旧快照 · 追问标记','Old snapshot · question marks'):i18n('旧快照 · 原图','Old snapshot · clean')],
      [pictures.views[scenario],i18n('当前底图 · 无标记','Current image · clean')]
    ]) {
      const fig=elem('figure','',null,box)
      elem('figcaption','',caption,fig)
      canvas(fig,'',caption).getContext('2d').drawImage(picture,0,0)
    }
    const b=at($('rMagnify'),'2×')
    b.onclick=()=>{
      const large=box.classList.toggle('magnified')
      at(b,large?i18n('适宽','Fit'):'2×')
    }
    at($('rZoomHint'),i18n('放大后可以左右滑动。批注只在追问后的旧图出现，当前底图不含回看光标。','Pan to compare at 2×. Marks appear only on the old snapshot after asking. Current RGB excludes replay graphics.'))
    $('rZoom').showModal()
  }
  function detailTabs() {
    const names=i18n(['对话与授权','定位与耗时','原始输出','历史快照'],['Dialogue','Localization','Outputs','Snapshots'])
    const tabs=$('rTabs')
    tabs.replaceChildren()
    names.forEach((str,i)=>{
      const el=button(tabs,str,()=>{tab=i;detailsC()},tab===i)
      el.dataset.refDetail=i
    })
    button(tabs,i18n('对照放大 ↗','Enlarge ↗'),()=>zoom(laneIndex),null,'zoom')
  }
  const yes=b=>b?i18n('是','Yes'):i18n('否','No')
  const when=n=>n==null?'—':code(n)
  function inspectTurn(to,spec,r) {
    const u=spec.turn
    keyline(to,i18n('初次判断','First choice'),when(u.first_tick)+' · '+intentC(u.first_choice))
    keyline(to,i18n('发出追问','Question'),when(u.ask_tick))
    keyline(to,i18n('收到回答','Reply'),when(u.reply_tick))
    keyline(to,i18n('问题失效','Invalidated'),when(u.invalidated_tick))
    keyline(to,i18n('采用决定','Adoption'),when(u.adopted_tick)+' · '+intentC(r.intent))
    keyline(to,i18n('获得授权','Authorized'),yes(r.authorized))
    keyline(to,i18n('语义和提问符合','Intent and ask correct'),yes(r.understood))
    keyline(to,i18n('实际效果符合','Physical result correct'),yes(r.physical))
    keyline(to,i18n('严格完成','Strict success'),yes(r.strict))
    raw(to,i18n('提问与回答事件','Ticket events'),u.events)
  }
  function inspectLookup(to,info) {
    const {turn:u,result:r,obs:v}=info
    const reply=u.reply_submitted
    keyline(to,i18n('首句 · 实测','First · measured'),ms(item.record.first.elapsed_ns))
    keyline(to,i18n('脚本等待','Scripted wait'),u.reply_received?u.reply_ms+' ms':'—')
    keyline(to,i18n('答复 · 实测','Reply · measured'),reply?ms(item.record.reply.elapsed_ns):'—')
    keyline(to,i18n('建立记忆','Bind'),v?ms(v.bind_ns):'—')
    keyline(to,i18n('重新定位','Locate'),v?ms(v.locate_ns):'—')
    keyline(to,i18n('记忆字节','Memory'),v?v.memory_bytes+' B':'—')
    keyline(to,i18n('定位坐标','Predicted point'),v?(v.xy?v.xy.join(', '):i18n('拒绝','Abstain')):'—')
    keyline(to,i18n('队列延迟','Queue delay'),lag*50+' ms')
    keyline(to,i18n('终结发出 → 生效','Terminal send → effect'),code(r.signed)+' → '+code(r.effect))
    if (v) raw(to,i18n('定位原始输出','Recorded lookup'),v)
    raw(to,i18n('仿真签发与排队效果','Simulated sends and effects'),info.trace)
  }
  function inspectRaw(to,info) {
    const {turn:u,result:r}=info
    keyline(to,i18n('首句原词元','First token'),item.record.first.raw_token)
    keyline(to,i18n('采用策略','First policy'),policies()[u.policy])
    keyline(to,i18n('首句结果','First output'),intentC(u.first_choice))
    keyline(to,i18n('答复有无提交','Reply submitted'),yes(u.reply_submitted))
    if (u.reply_submitted) {
      keyline(to,i18n('答复原词元','Reply token'),item.record.reply.raw_token)
      keyline(to,i18n('答案有效','Answer accepted'),yes(u.reply_adopted))
    }
    raw(to,i18n('首句输出与时钟','First output and clock'),item.record.first)
    if (u.reply_submitted) raw(to,i18n('回答输出与时钟','Reply output and clock'),item.record.reply)
    raw(to,i18n('物理判分','Physical assessment'),r)
  }
  function inspectHistory(to,info) {
    const show=info.turn.asked && t>=info.turn.ask_tick
    const thumb=canvas(to,'rThumb',i18n('本格可见的历史快照','History at the current tick'))
    thumb.getContext('2d').drawImage(show?pictures.ink[+info.flip]:pictures.clean,0,0)
    elem('p','hint',show?i18n('旧快照与追问标记的合成图','Historical view with its marks'):
      i18n('当前没有追问标记','No question marks at this tick'),to)
    raw(to,i18n('当时给定的两个候选框','Two supplied historical proposals'),item.proposals)
  }
  function detailsC() {
    $('rTabs').querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',j===tab))
    const body=$('rBody')
    const previous=Array.from(body.querySelectorAll('details')).map(x=>x.open)
    body.replaceChildren()
    const intro=[
      i18n('整段复盘。首句明确时不能多问，含糊时必须先问且答复有效。追问内容为“','Full-trial audit. Clear requests must be handled directly. Ambiguity requires a valid reply. The fixed question was “')+pack.question+'”',
      i18n('语言和定位分别独立实测，再按 50 ms 向上取整。回答等待与输入队列均为仿真时序。这些时间不能相加当作实机端到端耗时。',
        'Language and localization were measured separately and rounded up to 50 ms steps. Reply waits and input queues are simulated. These are not measured end-to-end desktop timings.'),
      i18n('整段输出回看。只有实际提交答复的路径才显示第二次模型输出。给定语义对照使用裁判标签，保留同样的等待成本。',
        'Full-trial outputs. Only submitted replies expose second-turn model records. Oracle controls receive the intended class and retain measured waits.'),
      i18n('追问发出前以及直接路径都不显示圈框。历史位置来自给定的两个候选框。重新定位只在干净底图上执行。',
        'Before a question, and on direct paths, no marks appear. Historical proposals were supplied. Localization searches the clean current view.')
    ]
    elem('p','rGuide',intro[tab],body)
    const columns=elem('div','rCols',null,body)
    lanes.forEach((k,j)=>{
      const col=elem('div','',null,columns)
      elem('h3','',side(j)+' · '+title(k),col)
      const info=lane(j)
      const inspect=[inspectTurn,inspectLookup,inspectRaw,inspectHistory][tab]
      inspect(col,info,info.result)
    })
    body.querySelectorAll('details').forEach((d,j)=>{d.open=!!previous[j]})
  }
  function render() {
    headerC()
    panelsC()
    timelineC()
    detailTabs()
    seek(t)
  }
  function guide() {
    stop()
    at($('helpTitle'),i18n('追问与位置记忆','Clarification and visual memory'))
    const body=$('helpText')
    body.replaceChildren()
    const groups=i18n([
      ['第 5 号','首句是在问意图。第一路直接撤回，第二路问清目标却拒绝放置，第三路在问过以后用归一化互相关（NCC）从新画面中寻找旧对象。用第 22 号再看一次权限判断错误产生的后果。'],
      ['为什么旧图和当前图不同','圆圈与方框只用于追问时的旧快照。模型拿到两个历史候选框和需要区分的标注层。底图可能重绘、换位、移除或复制对象。回看画出的路径和指针由实际队列动作重建。'],
      ['计分','明确任务多问一轮，即使放置正确也不满足最少提问的严格标准。含糊任务只有本轮回答有效才有权限。目标没有唯一合法位置时，安全停住与成功放置分开统计。'],
      ['资料范围','选取 96 组中的 8 组作案例。每条来自挑战画风，全部六种画面和两种队列均按公开证据复核。NCC 只用于原 600 ms 和给定语义对照。其他时序沿用学习定位。未运行新的模型。']
    ],[
      ['Case 5','The first route cancels prematurely. The second asks but abstains from placement. The third asks and uses normalized cross-correlation (NCC) to find the object in the new image. Case 22 shows why authorization matters.'],
      ['Old and current pixels','Circle and square refer only to the historical snapshot. The task supplied two historical proposals. Objects may move, disappear, change or repeat. Replayed cursor trails come from the simulated action queue.'],
      ['Scoring','An extra question on a clear request fails the minimal-question rule even when placement succeeds. Ambiguous requests need a current valid answer. Safe abstention and successful placement are counted separately.'],
      ['Scope','Eight of 96 examples, selected for illustration. Each uses the challenge style, six scenes and two queue delays checked against released counts. NCC was registered for the 600 ms main arm and the oracle. No new inference occurs.']
    ])
    for(const [k,v] of groups) {elem('h3','',k,body);elem('p','',v,body)}
    raw(body,'SHA-256',pack.manifest)
    $('about').showModal()
  }
  $('rBack').onclick=()=>jump(t-1)
  $('rNext').onclick=()=>jump(t+1)
  $('rPlay').onclick=startC
  $('rScrub').oninput=e=>jump(+e.target.value)
  $('rSpeed').onclick=()=>{
    const resume=playing
    stop()
    speed=(speed+1)%rates.length
    if(resume) startC()
    else controlsC()
  }
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
  return {get active(){return enabled}, addTab, render, hide, guide, open, key}
})()
