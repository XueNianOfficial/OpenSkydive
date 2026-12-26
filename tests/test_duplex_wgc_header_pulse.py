"""CPU-only P2 event-triggered pulse proof; no Tk creation/native UI/device."""
from dataclasses import asdict,replace
from hashlib import sha256
import itertools,json,math,threading,subprocess
from types import SimpleNamespace
import numpy as np
import pytest

from openskydive.duplex import ARENA_H,ARENA_W,ROOT
from openskydive.duplex.passive_scene_runner import (
    WITNESS_H,WITNESS_ZERO,WITNESS_ONE,WITNESS_CELL_W,ReadyScene,SceneOracle,
    TargetBox,SceneEvent,CollectionResult,AcceptedScene,manifest_scenes,scene_digest,witness_hex,
    witness_bits,decode_visual_witness,
)
from openskydive.duplex.passive_scene_wgc_pulse import (
    BLOCKS,COLORS,PERIOD_MS,MAX_PULSES,TAIL_RESERVE_TICKS,TRACE_FILE,
    FutureDiscardInbox,PulsePump,PulseTkSceneRenderer,bits_for,decode_pulse_header,
    attest_pulse,policy,pulse_plan_context,trace_summary,SOURCE_FILES,HELPER_SHA256,encode_request_line,TRACE_SCOPE,
)
from openskydive.duplex.passive_scene_wgc import WgcWriterSession,prepare_output,AckJournal,write_result
from openskydive.duplex.wgc_owned_provider import WgcOwnedFrame,WindowAttestation,WgcBoundaryError
from openskydive.duplex.wgc_owned_stage_provider import StageTraceLedger,RESERVE_TICKS

RUN='run';HELPER='a'*64;SESSION='b'*32;PLAN='c'*64
OWNER=WindowAttestation(10,20,30,40,80,56,960,624,500)


def ready_at(g=1,t=100.):
    spec=manifest_scenes(2,2)[g-1]
    oracle=SceneOracle(spec.scene_id,spec.app,spec.state,spec.page,spec.layout_family,spec.font_family,(TargetBox('page_flip',(5.,5.,20.,20.)),))
    dg=scene_digest(spec,oracle)
    return ReadyScene(g,spec,oracle,dg,witness_hex(g,dg),t,t+3.)


def base_header(r):
    hdr=np.zeros((WITNESS_H,ARENA_W,3),np.uint8)
    for i,bit in enumerate(witness_bits(r.witness_hex)):hdr[:,i*WITNESS_CELL_W:(i+1)*WITNESS_CELL_W]=[WITNESS_ZERO,WITNESS_ONE][bit]
    return hdr


def overlay(hdr,pulse_id):
    out=hdr.copy()
    for b,bit in zip(BLOCKS,bits_for(pulse_id)):
        x0,y0,x1,y1=b;out[y0:y1,x0:x1]=COLORS[bit]
    return out


def future(r,seq=23):
    ready=math.ceil(r.published_at*1e7);deadline=math.floor(r.deadline*1e7)
    return dict(schema_version=1,trace_variant='wgc_stage_p0_v1',run_id=RUN,session_id=SESSION,helper_sha256=HELPER,
        generation=r.generation,sequence=seq,qpc_100ns=ready+1_000_100,ready_qpc_100ns=ready,
        deadline_qpc_100ns=deadline,work_deadline_qpc_100ns=deadline-RESERVE_TICKS,
        stage='future_discard',phase='X',arg0=ready+1_015_000,arg1=ready+1_000_000,parent_received_at=r.published_at+.1001)


class Harness:
    def __init__(self,r=None):
        self.r=r or ready_at();self.current=self.r;self.t=self.r.published_at;self.live=True;self.draws=[];self.checks=0
        self.inbox=FutureDiscardInbox();self.pump=PulsePump(RUN,HELPER,self.inbox,lambda:self.t,lambda:self.current,lambda:self.live,self.guard,self.paint)
    def guard(self):self.checks+=1
    def paint(self,r,i):
        assert self.pump.records[-1].pulse_id==i and self.pump.records[-1].generation==r.generation
        self.draws.append((r.generation,i,self.t))
    def trigger(self):
        self.inbox.notify(future(self.r));self.t=self.r.published_at+.12;self.pump.pump()


@pytest.mark.parametrize('g',[1,2,3,4])
def test_all_positive_ids_keep_exact_witness_samples_and_model_crop(g):
    r=ready_at(g);hdr=base_header(r);rgb=np.full((ARENA_H,ARENA_W,3),123,np.uint8)
    full=np.concatenate((hdr,rgb),axis=0)
    assert decode_pulse_header(hdr,r.witness_hex)==0
    for pid in range(1,9):
        modified=overlay(hdr,pid);reconstructed=np.concatenate((modified,rgb),axis=0)
        assert decode_visual_witness(modified)==r.witness_hex and decode_pulse_header(modified,r.witness_hex)==pid
        assert np.array_equal(full[8:16],reconstructed[8:16])
        assert np.array_equal(full[WITNESS_H:],reconstructed[WITNESS_H:])
        allowed=np.zeros(hdr.shape[:2],bool)
        for x0,y0,x1,y1 in BLOCKS:allowed[y0:y1,x0:x1]=True
        assert np.all(~np.any(modified!=hdr,axis=2)|allowed)
    assert min(sum(x!=y for x,y in zip(bits_for(a),bits_for(b))) for a,b in itertools.combinations(range(1,9),2))>=4


@pytest.mark.parametrize('which',['mixed','wrong_bit','wrong_witness','wrong_baseline'])
def test_partial_unknown_or_corrupt_marker_never_baseline(which):
    r=ready_at();hdr=overlay(base_header(r),3)
    if which=='mixed':
        x0,y0,x1,y1=BLOCKS[3];hdr[y0:y1,x0:x1]=base_header(r)[y0:y1,x0:x1]
    elif which=='wrong_bit':
        x0,y0,x1,y1=BLOCKS[3];hdr[y0:y1,x0:x1]=COLORS[1-bits_for(3)[3]]
    elif which=='wrong_witness':hdr[8:16,6:14]=[255,255,255]
    else:
        hdr=base_header(r);x0,y0,x1,y1=BLOCKS[0];hdr[y0:y1,x0:x1]=[0,0,0]
    with pytest.raises(ValueError):decode_pulse_header(hdr,r.witness_hex)


def test_no_pulse_without_validated_discard_and_first_only():
    h=Harness()
    for t in (100.1,100.2,100.7,101.7):h.t=t;h.pump.pump()
    assert h.draws==[]
    h.trigger();h.inbox.notify(future(h.r,24));h.t+=.2;h.pump.pump()
    assert [x[1] for x in h.draws]==[1,2] and all(r.trigger_sequence==23 for r in h.pump.records)


def test_max_eight_spacing_no_catchup_and_no_late_paint():
    h=Harness();h.trigger()
    h.t+=.4;h.pump.pump();assert len(h.draws)==2
    h.pump.pump();assert len(h.draws)==2
    for _ in range(7):h.t+=.13;h.pump.pump()
    assert [x[1] for x in h.draws]==list(range(1,9))
    assert all(b[2]-a[2]+1e-9>=PERIOD_MS/1000 for a,b in zip(h.draws,h.draws[1:]))
    assert h.checks==8
    h.t=102.9;h.pump.pump();assert len(h.draws)==8


@pytest.mark.parametrize('mode',['cancel','next_generation','user_input','cutoff','ack_pending','guard_fail'])
def test_stale_canceled_user_or_late_cannot_mutate(mode):
    h=Harness();h.trigger();h.t+=.2
    if mode in ('cancel','ack_pending'):h.current=None
    elif mode=='next_generation':h.current=ready_at(2,100.25)
    elif mode=='user_input':h.live=False
    elif mode=='cutoff':h.t=(future(h.r)['work_deadline_qpc_100ns']-TAIL_RESERVE_TICKS)/1e7
    else:
        h.pump.guard=lambda:(_ for _ in ()).throw(RuntimeError('ownership lost'))
        with pytest.raises(RuntimeError):h.pump.pump()
        assert len(h.draws)==1;return
    h.pump.pump();assert len(h.draws)==1


def test_future_or_stale_signal_identity_does_not_paint():
    h=Harness();h.inbox.notify(future(ready_at(2)));h.t+=.12
    with pytest.raises(ValueError):h.pump.pump()
    assert not h.draws
    h=Harness();bad=future(h.r);bad['run_id']='foreign';h.inbox.notify(bad);h.t+=.12
    with pytest.raises(ValueError):h.pump.pump()
    assert not h.draws
    h=Harness(ready_at(2));h.inbox.notify(future(ready_at()));h.t+=.12;h.pump.pump()
    assert not h.draws


@pytest.mark.parametrize('mode',['baseline','valid','unissued','before_request','old_future','foreign_session'])
def test_actual_header_attestation_request_and_strict_frame(mode):
    h=Harness();h.trigger();r=h.r;req=h.pump.records[0]
    hdr=base_header(r) if mode=='baseline' else overlay(base_header(r),1 if mode!='unissued' else 2)
    q=req.requested_qpc_100ns+200
    if mode=='before_request':q=req.requested_qpc_100ns-1
    if mode=='old_future':q=req.rejected_frame_qpc_100ns
    proof=SimpleNamespace(qpc_frame_100ns=q,qpc_capture_end_100ns=q+100,run_id=RUN,helper_sha256=HELPER,
                          session_id=SESSION if mode!='foreign_session' else 'd'*32)
    if mode in ('baseline','valid'):
        out=attest_pulse(r,proof,hdr,tuple(h.pump.records))
        assert out['pulse_id']==(0 if mode=='baseline' else 1) and out['post_discard_pulse_correlated']==(mode=='valid')
    else:
        with pytest.raises(ValueError):attest_pulse(r,proof,hdr,tuple(h.pump.records))


def test_fake_canvas_only_prebuilt_hidden_header_items_change():
    class Canvas:
        def __init__(self):self.items={};self.count=0;self.edits=[]
        def delete(self,arg):assert arg=='all';self.items.clear()
        def create_rectangle(self,*r,**kw):self.count+=1;self.items[self.count]=(r,kw);return self.count
        def itemconfigure(self,i,**kw):self.edits.append(i);self.items[i][1].update(kw)
    r=ready_at();renderer=object.__new__(PulseTkSceneRenderer);renderer.marker=Canvas();renderer.spec=r.spec
    renderer.witness(witness_bits(r.witness_hex));original=dict(renderer.marker.items)
    assert len(original)==56 and all(original[i][1]['state']=='hidden' for i in renderer._pulse_items)
    renderer.pulse(r,5)
    assert tuple(renderer.marker.edits)==renderer._pulse_items and all(renderer.marker.items[i][1]['state']=='normal' for i in renderer._pulse_items)
    with pytest.raises(ValueError):renderer.pulse(ready_at(2),1)


@pytest.mark.parametrize('bad',[False,True])
def test_stage_reader_only_enqueues_validated_future_discard(tmp_path,bad):
    inbox=FutureDiscardInbox();l=StageTraceLedger(tmp_path,RUN,HELPER,PLAN,future_discard_sink=inbox.notify);l.bind_session(SESSION)
    r=ready_at();t=future(r);l.expect(1,t['ready_qpc_100ns'],t['deadline_qpc_100ns'],t['work_deadline_qpc_100ns'])
    prefix=[('command','E')]+[(s,p) for s in ('item','device','pool_session','start_capture','frame_wait','surface','staging','copy_map','rgb_copy','frame_close') for p in ('B','E')]
    for seq,(stage,phase) in enumerate(prefix,1):
        q=t['ready_qpc_100ns']+seq*100
        line=f'P0TRACE 1 1 {seq} {q} {t["ready_qpc_100ns"]} {t["deadline_qpc_100ns"]} {t["work_deadline_qpc_100ns"]} {stage} {phase} 0 0\n'.encode()
        l.accept_line(line,100.2)
    assert inbox.take() is None
    order=len(prefix)+1;a=t['arg0'];b=t['arg1'];q=t['qpc_100ns']
    line=f'P0TRACE 1 1 {order} {q} {t["ready_qpc_100ns"]} {t["deadline_qpc_100ns"]} {t["work_deadline_qpc_100ns"]} future_discard X {a if not bad else b} {b}\n'.encode()
    if bad:
        with pytest.raises(WgcBoundaryError):l.accept_line(line,100.2)
        assert inbox.take() is None
    else:
        l.accept_line(line,100.2);signal=inbox.take();assert signal['generation']==1 and signal['sequence']==order and signal['arg0']==a
    l.finish(True)


@pytest.mark.parametrize('mode',['baseline','positive','unissued','future_stamp'])
def test_writer_keeps_old_strict_QPC_and_only_persists_attested_positive(tmp_path,mode):
    h=Harness();h.trigger();r=h.r;req=h.pump.records[0];hdr=base_header(r)
    if mode!='baseline':hdr=overlay(hdr,2 if mode=='unissued' else 1)
    rgb=np.full((ARENA_H,ARENA_W,3),44,np.uint8);f=req.requested_qpc_100ns+1000;b=f-500;e=f+2000
    if mode=='future_stamp':f=e+100
    h.t=e/1e7+.003
    frame=WgcOwnedFrame(rgb,hdr,sha256(rgb.tobytes()).hexdigest(),sha256(hdr.tobytes()).hexdigest(),sha256(hdr.tobytes()+rgb.tobytes()).hexdigest(),
        r.witness_hex,f,b,e,h.t,RUN,SESSION,HELPER,OWNER,1,r.scene_digest,r.published_at,r.deadline)
    class Provider:
        def arm(self):pass
        def capture_ready(self,ready):return frame
        def close(self):pass
    specs=manifest_scenes(2,2);out=tmp_path/'out';prepare_output(out,RUN,HELPER,specs)
    seen=[]
    def verify(rr,proof,header):
        seen.append(1);return attest_pulse(rr,proof,header,tuple(h.pump.records))
    s=WgcWriterSession(Provider(),out,RUN,HELPER,lambda:None,threading.Event(),lambda *a:None,lambda:h.t,pulse_attestor=verify)
    s.arm()
    if mode in ('unissued','future_stamp'):
        with pytest.raises(ValueError):s.persist(r)
        assert not list((out/'frames').glob('*'))
        assert bool(seen)==(mode=='unissued')
    else:
        a=s.persist(r)
        with np.load(out/a.frame_ref,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            assert meta['header_pulse_observation']['post_discard_pulse_correlated']==(mode=='positive')
            assert np.array_equal(z['rgb'],rgb) and np.array_equal(z['witness_rgb'],hdr)


def test_pulse_plan_requires_explicit_mode_and_pins(tmp_path):
    pins={src:sha256((ROOT/src).read_bytes()).hexdigest() for src in SOURCE_FILES}
    p=tmp_path/'plan.json';p.write_text(json.dumps({'header_pulse_policy':policy(),'source_sha256':pins}))
    stage={'source_plan_sha256':sha256(p.read_bytes()).hexdigest(),'helper_sha256':HELPER_SHA256}
    ctx=pulse_plan_context(stage,p,True)
    assert ctx['diagnostic_only'] and not ctx['training_admissible'] and ctx['trace_scope']==TRACE_SCOPE
    with pytest.raises(ValueError):pulse_plan_context(stage,p,False)
    with pytest.raises(ValueError):pulse_plan_context(None,None,True)
    with pytest.raises(ValueError):pulse_plan_context(dict(stage,helper_sha256='a'*64),p,True)
    for altered in ({**pins,SOURCE_FILES[0]:'e'*64},{k:v for k,v in pins.items() if k!=SOURCE_FILES[0]},{**pins,'other.txt':'e'*64}):
        p.write_text(json.dumps({'header_pulse_policy':policy(),'source_sha256':altered}))
        with pytest.raises(ValueError):pulse_plan_context({**stage,'source_plan_sha256':sha256(p.read_bytes()).hexdigest()},p,True)


def test_write_time_trace_line_size_cap_and_exact_allowlist():
    h=Harness();h.trigger();request=h.pump.records[0]
    assert len(SOURCE_FILES)==len(set(SOURCE_FILES))==22
    assert json.loads(encode_request_line(request))['requested_qpc_100ns']==request.requested_qpc_100ns
    with pytest.raises(ValueError):encode_request_line(replace(request,run_id='x'*9000))
    with pytest.raises(ValueError):encode_request_line({'bad':'row'})



@pytest.mark.parametrize('mode',['good','duplicate','wrong_digest','late','wrong_trigger','missing'])
def test_durable_request_sideband_bound_to_failed_ready_and_native_trigger(tmp_path,mode):
    h=Harness();h.trigger();r=h.r;row=asdict(h.pump.records[0]);ctx={'source_plan_sha256':PLAN,'helper_sha256':HELPER,**policy()}
    if mode=='wrong_digest':row['scene_digest']='d'*64
    elif mode=='late':row['requested_at']=102.9;row['requested_qpc_100ns']=math.ceil(102.9*1e7)
    elif mode=='wrong_trigger':row['trigger_sequence']=9
    rows=[row,row] if mode=='duplicate' else [] if mode=='missing' else [row]
    (tmp_path/TRACE_FILE).write_text(''.join(json.dumps(x)+'\n' for x in rows))
    (tmp_path/'native_stage_trace.jsonl').write_text(json.dumps(future(r))+'\n')
    result=CollectionResult(False,'timeout',(),(SceneEvent('ready_published',1,100.),SceneEvent('abort',1,102.98)))
    if mode=='good':
        out=trace_summary(tmp_path,RUN,ctx,1,result,manifest_scenes(2,2))
        assert out['record_count']==out['durable_count']==1 and out['sha256']==sha256((tmp_path/TRACE_FILE).read_bytes()).hexdigest()
    else:
        with pytest.raises((ValueError,KeyError)):trace_summary(tmp_path,RUN,ctx,1 if mode=='missing' else len(rows),result,manifest_scenes(2,2))


@pytest.mark.parametrize('mode',['baseline','static_future_no_pulse','pulse_recovers','all_future'])
def test_fake_static_future_pulse_and_no_extra_ack(tmp_path,mode):
    """Counterfactual CPU harness, not an assertion about native WGC callbacks."""
    h=Harness();r=h.r;rgb=np.full((ARENA_H,ARENA_W,3),31,np.uint8)
    class FakeCapture:
        def arm(self):pass
        def close(self):pass
        def capture_ready(self,ready):
            assert ready is r
            if mode=='baseline':
                h.t=100.14;hdr=base_header(r)
            elif mode=='static_future_no_pulse':
                h.t=102.95;raise WgcBoundaryError('mock future discarded, no second qualifying frame')
            else:
                h.trigger()
                if mode=='all_future':
                    for _ in range(8):h.t+=.13;h.pump.pump()
                    h.t=102.95;raise WgcBoundaryError('mock all candidate stamps future; fixed deadline')
                hdr=overlay(base_header(r),h.pump.records[-1].pulse_id);h.t+=.015
            end=math.floor(h.t*1e7)-3000;stamp=end-500;begin=stamp-100
            return WgcOwnedFrame(rgb,hdr,sha256(rgb.tobytes()).hexdigest(),sha256(hdr.tobytes()).hexdigest(),
                sha256(hdr.tobytes()+rgb.tobytes()).hexdigest(),r.witness_hex,stamp,begin,end,h.t,RUN,SESSION,HELPER,OWNER,
                1,r.scene_digest,r.published_at,r.deadline)
    out=tmp_path/'out';specs=manifest_scenes(2,2);prepare_output(out,RUN,HELPER,specs)
    writer=WgcWriterSession(FakeCapture(),out,RUN,HELPER,lambda:None,threading.Event(),lambda *a:None,
                             lambda:h.t,pulse_attestor=lambda ready,proof,hdr:attest_pulse(ready,proof,hdr,tuple(h.pump.records)))
    writer.arm();journal=AckJournal(out,RUN,HELPER)
    if mode in ('static_future_no_pulse','all_future'):
        with pytest.raises(WgcBoundaryError):writer.persist(r)
        assert not list((out/'frames').glob('*')) and not journal.rows()
        assert len(h.pump.records)==(8 if mode=='all_future' else 0)
        with pytest.raises(ValueError):writer.persist(r) # poisoned, no retry
    else:
        ack=writer.persist(r);h.current=None
        journal.flush((AcceptedScene(r,ack,h.t+.01),))
        assert len(journal.rows())==1 and len(list((out/'frames').glob('*.npz')))==1
        h.t+=.1;h.pump.pump()
        assert len(h.pump.records)==(1 if mode=='pulse_recovers' else 0)
        with np.load(out/ack.frame_ref,allow_pickle=False) as z:
            proof=json.loads(str(z['meta']))['header_pulse_observation']
            assert proof['post_discard_pulse_correlated']==(mode=='pulse_recovers')


@pytest.mark.parametrize('missing',[False,True])
def test_final_manifest_p2_request_only_trace_failure_closed(tmp_path,missing):
    h=Harness();h.trigger();r=h.r;specs=manifest_scenes(2,2)
    stage_ctx={'variant':'wgc_stage_p0_v1','source_plan_sha256':PLAN,'helper_sha256':HELPER_SHA256,
        'trace_file':'native_stage_trace.jsonl','trace_manifest':'stage_trace_manifest.json','diagnostic_only':True,'training_admissible':False}
    pulse_ctx={'source_plan_sha256':PLAN,'helper_sha256':HELPER_SHA256,**policy()}
    out=tmp_path/'out';prepare_output(out,RUN,HELPER_SHA256,specs,stage_context=stage_ctx,pulse_context=pulse_ctx)
    trigger=future(r);trigger['helper_sha256']=HELPER_SHA256
    stage_line=(json.dumps(trigger)+'\n').encode()
    (out/'native_stage_trace.jsonl').write_bytes(stage_line)
    stage_summary=dict(run_id=RUN,helper_sha256=HELPER_SHA256,source_plan_sha256=PLAN,trace_variant='wgc_stage_p0_v1',
        trace_file='native_stage_trace.jsonl',trace_sha256=sha256(stage_line).hexdigest(),record_count=1,durable_count=1,
        session_id=SESSION,drained=True,overflow=False,error='',complete=False)
    (out/'stage_trace_manifest.json').write_text(json.dumps(stage_summary))
    if not missing:(out/TRACE_FILE).write_text(encode_request_line(replace(h.pump.records[0],helper_sha256=HELPER_SHA256)))
    result=CollectionResult(False,'timeout',(),(SceneEvent('ready_published',1,100.),SceneEvent('abort',1,102.98)))
    final=write_result(out,RUN,HELPER_SHA256,specs,result,AckJournal(out,RUN,HELPER_SHA256),stage_context=stage_ctx,pulse_context=pulse_ctx,pulse_count=1)
    assert not final['complete'] and not final['training_admissible'] and final['header_pulse_instrumentation']==pulse_ctx
    assert final['diagnostic_failed']==missing
    if missing:assert final['header_pulse_trace']['record_count'] is None
    else:assert final['header_pulse_trace']['record_count']==1==final['header_pulse_trace']['durable_count']


P2_PLAN=ROOT/'research/duplex_wgc_p2_header_pulse_replay_plan.json'
P2_SHA='15bb71761115ef289177ab3c964fe161c29a5d22825a014a6f5068f3233c0b26'


def test_frozen_p2_same_exact16_source_and_no_implicit_opt_in():
    from openskydive.duplex.passive_scene_wgc_manifest import select_wgc_capture_plan
    from openskydive.duplex.passive_scene_wgc_tk import stage_plan_context
    old=json.loads((ROOT/'research/duplex_wgc_p0_strict16_replay_plan.json').read_text(encoding='utf-8'))
    p=json.loads(P2_PLAN.read_text(encoding='utf-8'))
    assert sha256(P2_PLAN.read_bytes()).hexdigest()==P2_SHA
    assert p['selected_specs']==old['selected_specs'] and p['scene_list_sha256']==old['scene_list_sha256']
    # P2 plan was actually executed at the immutable pre-acquisition source
    # checkpoint. New separate acquisition adapter edits are not valid old pins.
    historical_edits={'openskydive/duplex/passive_scene_wgc.py','openskydive/duplex/passive_scene_wgc_tk.py'}
    for source,digest in p['source_sha256'].items():
        data=subprocess.check_output(['git','show','ab10c23:'+source],cwd=ROOT) if source in historical_edits else (ROOT/source).read_bytes()
        assert sha256(data).hexdigest()==digest
    assert p['helper_pins']==old['helper_pins'] and p['stage_helper_sha256']==HELPER_SHA256
    assert p['max_seconds']==14 and p['parent_ready_timeout_seconds']==3 and p['response_reserve_100ns']==RESERVE_TICKS
    s,_=select_wgc_capture_plan(10,6,balanced_pilot=True,train_seed_base=83000,val_seed_base=129000)
    st=stage_plan_context(s,HELPER_SHA256,P2_PLAN,P2_SHA,True)
    # Old diagnostic plan is historical; current source changed under the
    # new acquisition adapter, so old plan must now fail source pin checking.
    with pytest.raises(ValueError,match='source pin mismatch'):pulse_plan_context(st,P2_PLAN,True)
    with pytest.raises(ValueError):pulse_plan_context(st,P2_PLAN,False)


@pytest.mark.skipif(__import__('os').name!='nt',reason='Windows supervisor contract (mocked child)')
def test_supervisor_explicit_p2_flag_propagates_only_to_fake_child(tmp_path,monkeypatch):
    import openskydive.duplex.passive_scene_wgc_tk as route
    monkeypatch.setattr(route,'OUT',tmp_path)
    monkeypatch.setattr(route,'ROOT',tmp_path)
    research=tmp_path/'research';research.mkdir()
    # Spawn-free hypothetical current diagnostic plan: exact live pins in a
    # temporary fixture, not the historical actual plan or an executable run.
    p=research/'fake_current_plan.json';d=json.loads(P2_PLAN.read_text(encoding='utf-8'))
    d['source_sha256']={source:sha256((ROOT/source).read_bytes()).hexdigest() for source in SOURCE_FILES}
    p.write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8');pin=sha256(p.read_bytes()).hexdigest()
    monkeypatch.setattr(route,'verified_helper',lambda *args:tmp_path/'openskydive_wgc_owned.exe')
    calls=[]
    def fake_popen(args,**kwargs):
        calls.append((args,kwargs));return object()
    monkeypatch.setattr(route.subprocess,'Popen',fake_popen)
    monkeypatch.setattr(route,'wait_owned_child',lambda p,t:(0,False))
    kwargs=dict(balanced_pilot=True,train_seed_base=83000,val_seed_base=129000,stage_p0=True,stage_plan=p,stage_plan_sha256=pin)
    with pytest.raises(ValueError):route.run_supervised_wgc(tmp_path/'rejected',10,6,14,tmp_path/'fake',HELPER_SHA256,**kwargs)
    assert not calls
    assert route.run_supervised_wgc(tmp_path/'fake-run',10,6,14,tmp_path/'fake',HELPER_SHA256,header_pulse_p2=True,**kwargs)==(0,False)
    args,options=calls[0]
    assert '--header-pulse-p2' in args and '--stage-p0' in args and '--balanced-pilot' in args
    assert args[args.index('--stage-plan-sha256')+1]==pin and args[args.index('--helper-sha256')+1]==HELPER_SHA256
    assert options['env']['CUDA_VISIBLE_DEVICES']=='-1'
