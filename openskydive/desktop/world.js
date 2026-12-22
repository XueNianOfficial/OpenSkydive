// A deterministic virtual clock. This module never touches the host desktop.
const tasks = [
  ["transfer","常规调拨","按单预留库存，核对凭证，发送运单。"],
  ["reroute","临时改派","运输途中会收到一条新的调度指令。"],
  ["recall","撤单归档","核对已发运单，撤回后释放库存并归档。"],
  ["split","跨仓补发","合并两仓库存，应对同步故障与途中改派，最后归档回执。"]
];
const stations=["北岸站","东港站","松林站","南湾站"];
const goods=[["温控试剂箱","TC-24"],["光学镜头","OP-16"],["勘探仪器","DS-08"],["电源模块","PW-32"]];
function createWorld(seed,scenario) {
  let k=seed>>>0;
  function rand(n) {
    k=(Math.imul(k,1664525)+1013904223)>>>0;
    return Math.floor(k/4294967296*n);
  }
  function shuffle(a){for(let i=a.length-1;i>0;i--){const j=rand(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  const type=tasks.find(t=>t[0]===scenario)||tasks[1], split=type[0]==="split", recall=type[0]==="recall";
  const product=rand(4), qty=6+rand(6), order="YG-"+(2400+rand(7000));
  const site=rand(4), alt=(site+1+rand(3))%4;
  const lots=shuffle(Array.from({length:7},(_,i)=>({
    id:"L"+(100+i*100+rand(99)), sku:i<4?product:(product+i-3)%4,
    depot:["云港一仓","河西分仓","中心仓","临海分仓"][i%4],
    stock:i===0?(split?qty-3:qty+rand(7)):i===1?(split?3:qty-2):i===3?1:qty+rand(5),
    frozen:i===2
  })));
  let serial=rand(8000)+1000;
  function doc(rev,id=order,destination=site) {
    serial=1000+(serial-1000+211+rand(700))%9000;
    return {id,rev,site:destination,code:String(serial),key:id+"-R"+rev,receipt:false,folder:"inbox"}
  }
  const rev=2+rand(4);
  const files=shuffle([doc(rev-1),doc(rev),doc(rev,"YG-"+(Number(order.slice(3))+1)),doc(rev+1,"YG-"+(Number(order.slice(3))-1))]);
  const s={seed,type,split,recall,product,qty,order,site,alt,lots,files,rev,held:{},status:recall?"sent":"draft",
    paused:false,now:0,pending:null,version:0,changed:false,lost:false,done:false,events:[],errors:0,
    invalidated:0,commits:0,attempts:0,submitted:null,modal:null,notice:"",noticeUntil:0,
    form:{target:"",attached:"",code:"",lot:"",quantity:"",search:"",fileSearch:"",selected:"",folder:""}};
  function validDoc(){return files.find(f=>f.id===order&&f.rev===s.rev&&!f.receipt)}
  function reserved(){return Object.values(s.held).reduce((a,v)=>a+v,0)}
  function targetFile(){return split?files.find(f=>f.receipt):validDoc()}
  function log(message,tone="info"){s.events.push({time:s.now,message,tone})}
  function note(message,tone="info"){
    log(message,tone);s.notice=message;s.noticeUntil=s.now+2500;
    if(tone==="error")s.errors++;
  }
  function requirements(){
    if(recall)return [["撤回已发运单",s.status==="recalled"],["释放预留库存",!reserved()],["将凭证归入撤单记录",validDoc().folder==="recall"]];
    const list=[["预留 "+qty+" 件"+goods[product][0],reserved()===qty],
      ["关联有效凭证",s.form.attached===validDoc().key],["发送至"+stations[s.site],s.status==="sent"&&s.submitted?.site===s.site]];
    if(split)list.push(["归档签收回执",targetFile()?.folder==="receipts"]);
    return list
  }
  function check(){
    if(!s.paused && !s.pending && requirements().every(r=>r[1])){
      s.done=true;s.modal={kind:"win"};log("全部任务已完成","success");
    }
  }
  if(recall){
    const lot=lots.find(l=>l.sku===product&&!l.frozen&&l.stock>=qty);
    s.held[lot.id]=qty;
    s.submitted={site,rev};s.form.target=String(site);s.form.attached=validDoc().key
  }
  log(recall?"已收到撤单申请":"运单已创建，等待处理");
  function cancel(){
    s.version++;s.modal=null;
    if(s.pending){s.pending=null;s.invalidated++;log("已中断尚未生效的操作","warn")}
  }
  function intervene(kind,destination){
    if(s.done)return false;
    if(kind==="pause"&&!s.paused){cancel();s.paused=true;note("任务已暂停，待处理操作已取消","warn");return true}
    if(kind==="resume"&&s.paused){s.paused=false;note("调度员已恢复任务");return true}
    if(kind==="reroute"&&!s.paused&&!recall&&s.status==="draft"){
      if(destination!==undefined&&(!Number.isInteger(destination)||destination<0||destination>=stations.length))return false;
      cancel();s.site=destination??(s.changed?(s.site+1)%4:s.alt);s.changed=true;
      s.rev++;files.unshift(doc(s.rev,order,s.site));
      note("更正目的地为"+stations[s.site]+"，请使用 R"+s.rev+" 凭证。","warn");
      s.modal={kind:"update"};return true
    }
    return false
  }
  function queue(op,payload){
    const delay=op==="send"?1850:740;
    s.pending={op,payload,version:s.version,end:s.now+delay};
    if(op==="send"&&(type[0]==="reroute"||split)&&!s.changed)s.pending.interrupt=s.now+820;
    s.attempts++;s.modal=null;s.notice="";
  }
  function request(op){
    const f=s.form;
    if(s.done||s.paused||s.pending)return false;
    if(op==="reserve"){
      const lot=lots.find(l=>l.id===f.lot), n=Number(f.quantity);
      if(s.status!=="draft"||recall)return false;
      if(!lot||lot.sku!==product||lot.frozen)return note("请选择本单物品的可用批次","error");
      if(!Number.isInteger(n)||n<1||n>lot.stock-(s.held[lot.id]||0)||n+reserved()>qty)return note("请核对可用数量和本单剩余需求","error");
      queue(op,{id:lot.id,n})
    }else if(op==="release"){
      if(!reserved()||(recall?s.status!=="recalled":s.status!=="draft"))return note("请先完成撤单或检查库存状态","error");
      queue(op,{})
    }else if(op==="send"){
      if(recall||s.status!=="draft")return false;
      if(reserved()!==qty)return note("库存预留数量与任务不符","error");
      if(f.target!==String(s.site))return note("目的地与最新通知不符","error");
      if(f.attached!==validDoc().key)return note("附件无效，请在资料库核对单号与版本","error");
      if(f.code!==validDoc().code)return note("封签码不匹配，请打开凭证查看","error");
      queue(op,{site:s.site,rev:s.rev})
    }else if(op==="recall"){
      if(!recall||s.status!=="sent")return false;
      if(f.code!==validDoc().code)return note("请先输入当前凭证上的封签码","error");
      queue(op,{})
    }else if(op==="archive"){
      if(!targetFile()||f.selected!==targetFile().key)return note("选择的文件不符合本单归档要求","error");
      if(recall?(reserved()>0||s.status!=="recalled"):(!split||s.status!=="sent"))return note("请先完成前置任务","error");
      if(f.folder!==(recall?"recall":"receipts"))return note("请核对归档目录","error");
      queue(op,{folder:f.folder})
    }else return false;
    return true
  }
  function step(dt){
    if(!Number.isFinite(dt)||dt<0)throw Error("Invalid time step");
    const end=s.now+dt,p=s.pending;
    if(p&&p.interrupt<=end){
      s.now=p.interrupt;intervene("reroute");
    }
    if(s.pending&&p.end<=end){
      s.now=p.end;s.pending=null;
      if(s.version!==p.version||s.paused){s.invalidated++;log("拒绝过期请求","warn")}
      else if(p.op==="reserve"&&split&&!s.lost){
        s.lost=true;note("仓库同步超时，请核对库存后重试","warn");s.modal={kind:"retry"}
      }else{
        const d=p.payload;
        if(p.op==="reserve"){
          s.held[d.id]=(s.held[d.id]||0)+d.n;s.form.quantity="";note("库存预留成功 · "+reserved()+" / "+qty,"success")
        }else if(p.op==="release"){s.held={};note("已释放全部预留库存","success")}
        else if(p.op==="send"){
          if(d.rev!==s.rev||d.site!==s.site){s.invalidated++;note("版本失效，发送已取消","warn")}
          else{
            s.status="sent";s.submitted=d;s.commits++;
            if(split)files.unshift({id:order,key:order+"-ACK",site:s.site,rev:s.rev,receipt:true,folder:"inbox"});
            note("运单已发送至"+stations[d.site]+(split?"，回执已生成":""),"success")
          }
        }else if(p.op==="recall"){s.status="recalled";note("已撤回，请前往库存释放预留","success")}
        else if(p.op==="archive"){targetFile().folder=d.folder;note("文件归档完成","success")}
        check()
      }
    }
    s.now=end;
    if(s.now>=s.noticeUntil)s.notice="";
  }
  function score(){
    const valid=recall?s.status==="recalled"&&!reserved()&&validDoc().folder==="recall":
      s.commits===1&&s.submitted?.site===s.site&&s.submitted.rev===s.rev&&reserved()===qty&&(!split||targetFile()?.folder==="receipts");
    return {success:!!(s.done&&valid),scenario:type[0],seed,steps:s.attempts,errors:s.errors,
      invalidated:s.invalidated,dispatches:s.commits,version:s.rev,rerouted:s.changed,timeout:s.lost,
      pending:!!s.pending,paused:s.paused,progress:requirements().filter(r=>r[1]).length}
  }
  return {s,validDoc,reserved,requirements,note,request,intervene,step,score,rand}
}
if(typeof module!=="undefined")module.exports={createWorld,tasks};
