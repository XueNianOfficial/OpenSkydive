"""CPU-only P0 absolute deadline, lifecycle ledger and optional provider tests."""
from pathlib import Path
import importlib.util,json,math,time
from hashlib import sha256
import pytest
from openskydive.duplex.wgc_owned_stage_provider import (StageTraceLedger,StageOwnedWgcProvider,absolute_budget,RESERVE_TICKS,MAX_TRACE_RECORDS)
from openskydive.duplex.wgc_owned_provider import WgcBoundaryError

RUN='run';SESSION='b'*32;HELPER='a'*64;PLAN='c'*64;READY=1000000;DEADLINE=31000000;WORK=30500000

def steps(repeat=False):
    names=['frame_wait','surface']+([] if repeat else ['staging'])+['copy_map','rgb_copy','frame_close']
    return [(x,y,0,0) for x in names for y in ('B','E')]

def full(future=False):
    out=[('command','E',0,0)]+[(x,y,0,0) for x in ('item','device','pool_session','start_capture') for y in ('B','E')]+steps()
    if future:out+=[('future_discard','X',2000000,1999999)]+steps(True)
    return out+[(x,y,0,0) for x in ('session_close','emit_frame') for y in ('B','E')]

def make(tmp_path):
    l=StageTraceLedger(tmp_path,RUN,HELPER,PLAN);l.bind_session(SESSION);l.expect(1,READY,DEADLINE,WORK);return l

def emit(l,records,gen=1,first=1):
    for i,(stage,phase,a,b) in enumerate(records,first):
        q=READY+i*100
        line=f'P0TRACE 1 {gen} {i} {q} {READY} {DEADLINE} {WORK} {stage} {phase} {a} {b}\n'.encode()
        l.accept_line(line,3.0)


def test_absolute_budget_no_extension_floor_and_reserve():
    assert absolute_budget(READY,DEADLINE,READY)==(WORK,2950)
    assert absolute_budget(READY,DEADLINE,WORK-1)==(WORK,0)
    assert absolute_budget(READY,DEADLINE,READY+12345)==(WORK,2948)
    for bad in ((READY,DEADLINE+1,READY),(READY,DEADLINE,READY-1),(READY,READY,READY)):
        assert absolute_budget(*bad)[1]==0
    assert absolute_budget(READY,DEADLINE,READY,0)==(0,0)


@pytest.mark.parametrize('future',[False,True])
def test_complete_lifecycle_durable_emit_and_exact_manifest(tmp_path,future):
    l=make(tmp_path);records=full(future);emit(l,records);l.wait_durable_emit(1,1);out=l.finish(True)
    assert out['complete'] and out['drained'] and out['record_count']==out['durable_count']==len(records)
    assert out['terminal_generations']==[{'generation':1,'stage':'emit_frame','sequence':len(records)}]
    assert out['trace_sha256']==sha256((tmp_path/'native_stage_trace.jsonl').read_bytes()).hexdigest()
    rows=[json.loads(x) for x in (tmp_path/'native_stage_trace.jsonl').read_text().splitlines()]
    assert rows[-1]==out['last_confirmed'] and rows[-1]['stage']=='emit_frame' and rows[-1]['phase']=='E'
    assert all(r['run_id']==RUN and r['session_id']==SESSION and r['helper_sha256']==HELPER for r in rows)


def test_open_native_phase_timeout_is_incomplete_durable_prefix(tmp_path):
    l=make(tmp_path);emit(l,[('command','E',0,0),('item','B',0,0)])
    with pytest.raises(WgcBoundaryError):l.wait_durable_emit(1,.01)
    out=l.finish(True);assert not out['complete'] and out['drained'] and out['last_confirmed']['stage']=='item' and out['last_confirmed']['phase']=='B';assert out['record_count']==out['durable_count']==2 and not out['terminal_generations']


def test_terminal_failure_diagnostic_never_authorizes_frame(tmp_path):
    l=make(tmp_path)
    emit(l,[('command','E',0,0),('item','B',0,0),('failure','X',0,0)])
    with pytest.raises(WgcBoundaryError):l.wait_durable_emit(1,.05)
    out=l.finish(True);assert out['complete'] and out['terminal_generations'][0]['stage']=='failure' and out['record_count']==3


@pytest.mark.parametrize('line',[
 b'P0TRACE 1 1 1 1000100 1000000 31000000 30500000 emit_frame E 0 0\n',
 b'P0TRACE 1 1 1000100 1000000 31000000 30500000 command E 1 0\n',
 b'P0TRACE 1 1 1000100 1000000 31000000 30500001 command E 0 0\n',
 b'P0TRACE 1 1 1000100 1000000 31000000 30500000 arbitrary_title E 0 0\n',
 b'P0TRACE 1 1 1000100 1000000 31000000 30500000 command E 0 0 extra\n',
])
def test_malformed_or_out_of_order_trace_cannot_authorize_frame(tmp_path,line):
    l=make(tmp_path)
    with pytest.raises(WgcBoundaryError):l.accept_line(line,3.0)
    with pytest.raises(WgcBoundaryError):l.wait_durable_emit(1,.01)
    out=l.finish(True);assert not out['complete'] and out['error'] and out['record_count']==0


def test_future_discard_requires_actual_future_stamp(tmp_path):
    l=make(tmp_path);prefix=full()[:-4];emit(l,prefix)
    with pytest.raises(WgcBoundaryError):emit(l,[('future_discard','X',10,10)],first=len(prefix)+1)
    assert not l.finish(True)['complete']


def test_optional_provider_command_uses_absolute_qpc_no_old_protocol_change(tmp_path):
    p=Path(__file__).with_name('test_duplex_wgc_owned_provider.py');spec=importlib.util.spec_from_file_location('p0fake',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    guard=mod.Guard();ready=mod.make_ready();owner=mod.WindowAttestation(100,11,12,123456,80,56,960,624,220)
    class FakeTransport:
        closed=False;commands=[]
        def transaction(self,line,timeout):
            self.commands.append(line)
            if line.startswith('ARM '):return 'ARMED 1000000000',b''
            return 'ERROR local mocked P0',b''
        def close(self):self.closed=True
    t=FakeTransport();provider=StageOwnedWgcProvider(Path('openskydive_wgc_owned.exe'),guard,expected_helper_sha256=HELPER,run_id=RUN,trace_output=tmp_path,source_plan_sha256=PLAN,allow_native_capture=True,transport_factory=lambda *args:t,attester=lambda _:owner,clock=lambda:100.)
    provider.arm()
    with pytest.raises(WgcBoundaryError):provider.capture_ready(ready)
    parts=t.commands[-1].split();assert parts[0]=='CAPTURE_STAGE' and parts[2]=='1' and int(parts[3])==math.ceil(ready.published_at*1e7) and int(parts[4])==math.floor(ready.deadline*1e7) and int(parts[5])==RESERVE_TICKS
    assert t.closed and (tmp_path/'stage_trace_manifest.json').exists()



def test_optional_p0_plan_binding_and_incomplete_trace_final_manifest(tmp_path,monkeypatch):
    from dataclasses import asdict
    from openskydive.duplex.passive_scene_runner import manifest_scenes,CollectionResult
    from openskydive.duplex.passive_scene_wgc import prepare_output,write_result,AckJournal
    import openskydive.duplex.passive_scene_wgc_tk as tkroute
    monkeypatch.setattr(tkroute,'ROOT',tmp_path);research=tmp_path/'research';research.mkdir();plan=research/'p0.json';specs=manifest_scenes(2,2)
    plan.write_text(json.dumps({'scenes':[asdict(x) for x in specs],'stage_helper_sha256':HELPER,'training_admissible':False}),encoding='utf-8');digest=sha256(plan.read_bytes()).hexdigest()
    ctx=tkroute.stage_plan_context(specs,HELPER,plan,digest,True)
    assert ctx['source_plan_sha256']==digest and ctx['diagnostic_only'] and not ctx['training_admissible']
    with pytest.raises(ValueError):tkroute.stage_plan_context(specs,HELPER,plan,'c'*64,True)
    with pytest.raises(ValueError):tkroute.stage_plan_context(specs,HELPER,plan,digest,False)
    out=tmp_path/'output';prepare_output(out,RUN,HELPER,specs,stage_context=ctx)
    l=StageTraceLedger(out,RUN,HELPER,digest);l.bind_session(SESSION);l.expect(1,READY,DEADLINE,WORK);emit(l,[('command','E',0,0),('item','B',0,0)]);sr=l.finish(True)
    final=write_result(out,RUN,HELPER,specs,CollectionResult(False,'stage timeout',(),()),AckJournal(out,RUN,HELPER),stage_context=ctx)
    assert not final['complete'] and not final['training_admissible'] and not final['diagnostic_failed']
    assert final['stage_instrumentation']==ctx and final['stage_trace']['record_count']==2 and not final['stage_trace']['complete']
    assert final['stage_trace']['manifest_sha256']==sha256((out/'stage_trace_manifest.json').read_bytes()).hexdigest()
    assert json.loads((out/'planned_manifest.json').read_text())['stage_instrumentation']==ctx


def test_p0_missing_stage_manifest_is_explicit_incomplete_diagnostic_failure(tmp_path):
    from openskydive.duplex.passive_scene_runner import manifest_scenes,CollectionResult
    from openskydive.duplex.passive_scene_wgc import prepare_output,write_result,AckJournal
    specs=manifest_scenes(2,2);ctx={'variant':'wgc_stage_p0_v1','source_plan_sha256':PLAN,'helper_sha256':HELPER,'trace_file':'native_stage_trace.jsonl','trace_manifest':'stage_trace_manifest.json','diagnostic_only':True,'training_admissible':False}
    out=tmp_path/'missing';prepare_output(out,RUN,HELPER,specs,stage_context=ctx)
    final=write_result(out,RUN,HELPER,specs,CollectionResult(False,'arm failed',(),()),AckJournal(out,RUN,HELPER),stage_context=ctx)
    assert not final['complete'] and final['diagnostic_failed'] and final['stage_trace']=={'manifest_sha256':None,'record_count':None,'complete':False}


@pytest.mark.parametrize('complete_trace',[True,False])
def test_fake_stderr_drain_separate_from_stdout_frame_and_exact_job_cleanup(tmp_path,complete_trace):
    import io,queue
    from openskydive.duplex.wgc_owned_stage_provider import StageHelperTransport
    from openskydive.duplex.wgc_owned_provider import MAX_RGB_BYTES,HELPNAME
    l=StageTraceLedger(tmp_path,RUN,HELPER,PLAN);l.bind_session(SESSION);r=math.floor(time.perf_counter()*1e7);d=r+30000000;w=d-RESERVE_TICKS;l.expect(1,r,d,w);exe=tmp_path/HELPNAME;exe.write_bytes(b'never executed fake');digest=sha256(exe.read_bytes()).hexdigest();records=full() if complete_trace else full()[:-1]
    class Stderr:
        def __init__(self):self.q=queue.Queue();self.closed=False
        def readline(self,_limit):return self.q.get(timeout=2)
        def close(self):self.closed=True
    class Stdin:
        def __init__(self,p):self.p=p;self.lines=[];self.closed=False
        def write(self,data):self.lines.append(data)
        def flush(self):
            for i,(stage,phase,a,b) in enumerate(records,1):
                self.p.stderr.q.put(f'P0TRACE 1 1 {i} {r} {r} {d} {w} {stage} {phase} {a} {b}\n'.encode())
        def close(self):self.closed=True
    class Process:
        def __init__(self):self.dead=False;self.stderr=Stderr();self.stdin=Stdin(self);self.stdout=io.BytesIO(f'FRAME {r} 960 624 {MAX_RGB_BYTES} {r} {r}\n'.encode()+bytes(MAX_RGB_BYTES))
        def poll(self):return 0 if self.dead else None
        def terminate(self):self.dead=True;self.stderr.q.put(b'')
        def kill(self):self.terminate()
        def wait(self,timeout):return 0
    proc=Process();job_closed=[]
    class Job:
        def close(self):job_closed.append(True);proc.terminate()
    t=StageHelperTransport(exe,'a'*64,digest,l,job_factory=lambda p:Job(),process_factory=lambda *a,**k:proc)
    line=f'CAPTURE_STAGE private 1 {r} {d} {RESERVE_TICKS}'
    if complete_trace:
        header,payload=t.transaction(line,.5);assert header.startswith('FRAME') and len(payload)==MAX_RGB_BYTES
    else:
        with pytest.raises(WgcBoundaryError):t.transaction(line,.05)
    t.close();assert job_closed==[True] and proc.dead and proc.stderr.closed
    result=json.loads((tmp_path/'stage_trace_manifest.json').read_text())
    assert result['complete'] is complete_trace and result['drained'] and result['durable_count']==len(records)
    assert 'private' not in (tmp_path/'native_stage_trace.jsonl').read_text()


@pytest.mark.parametrize('qpc,received',[(DEADLINE+1,3.2),(READY,3.1001),(READY+100,0.1)])
def test_late_or_future_native_trace_is_not_accepted(tmp_path,qpc,received):
    l=make(tmp_path);line=f'P0TRACE 1 1 1 {qpc} {READY} {DEADLINE} {WORK} command E 0 0\n'.encode()
    with pytest.raises(WgcBoundaryError):l.accept_line(line,received)
    out=l.finish(True);assert out['error'] and not out['complete'] and out['record_count']==0


def test_empty_arm_only_trace_is_not_complete(tmp_path):
    l=StageTraceLedger(tmp_path,RUN,HELPER,PLAN);l.bind_session(SESSION);out=l.finish(True)
    assert not out['complete'] and out['record_count']==0 and out['generation_count']==0


def test_frame_capture_end_must_precede_work_deadline(tmp_path):
    l=make(tmp_path)
    l.check_frame_work_boundary(1,f'FRAME {READY} 960 624 100 {READY} {WORK-1}')
    with pytest.raises(WgcBoundaryError):l.check_frame_work_boundary(1,f'FRAME {READY} 960 624 100 {READY} {WORK}')
    l.finish(True)
