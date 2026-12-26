"""CPU-only exact schema-3 whole-run acquisition contract and writer tests."""
from dataclasses import asdict,replace
from hashlib import sha256
import json,math,os,threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from openskydive.duplex import ROOT,ARENA_W,ARENA_H
from openskydive.duplex.passive_scene_runner import (
    ReadyScene,SceneOracle,TargetBox,SceneEvent,CollectionResult,AcceptedScene,
    WITNESS_H,WITNESS_CELL_W,WITNESS_ONE,WITNESS_ZERO,canonical_json,witness_bits,witness_hex,scene_digest,
)
from openskydive.duplex.passive_scene_wgc_pulse import HELPER_SHA256,attest_pulse,TRACE_FILE
from openskydive.duplex.passive_scene_wgc import WgcWriterSession,AckJournal,prepare_output,write_result,context
from openskydive.duplex.wgc_owned_provider import WgcOwnedFrame,WindowAttestation
from openskydive.duplex.wgc_owned_stage_provider import StageTraceLedger,RESERVE_TICKS
from openskydive.duplex import passive_scene_wgc_shard as shard

SESSION='b'*32
OWNER=WindowAttestation(10,20,30,40,80,56,960,624,500)


def put(path,obj):
    path.write_bytes(canonical_json(obj)+b'\n');return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def bound(tmp_path,monkeypatch):
    from openskydive.duplex import passive_scene_wgc_shard as s
    # Isolated complete source-pin fixture. No production files or registry
    # outputs change and no actual acquisition is executable.
    repo=tmp_path/'repo';research=repo/'research';research.mkdir(parents=True)
    pins={}
    for ref in s.ACQUISITION_SOURCE_FILES:
        src=ROOT/ref;dest=repo/ref;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(src.read_bytes())
        pins[ref]=sha256(dest.read_bytes()).hexdigest()
    monkeypatch.setattr(s,'ROOT',repo);monkeypatch.setattr(s,'OUT',repo/'artifacts'/'duplex')
    bundle={'schema':s.SOURCE_SCHEMA,'source_sha256':pins};bp=research/'source.json';put(bp,bundle);bsha=s.json_digest(bundle)
    draft_file=research/'duplex_wgc_whole4_registry_draft.json';draft_file.write_bytes((ROOT/shard.DRAFT_PATH).read_bytes())
    draft=json.loads(draft_file.read_text(encoding='utf-8'))['registry_template']
    registry={**draft,'schema':s.REGISTRY_SCHEMA,'domain':s.DOMAIN,'helper_sha256':HELPER_SHA256,'source_bundle_sha256':bsha}
    rp=research/'registry.json';put(rp,registry);rsha=s.json_digest(registry)
    plans={}
    for row in (registry['shards'][0],next(x for x in registry['shards'] if x['fold']=='val')):
        ass=s.assignment_for(registry,row,rsha);path=research/(row['shard_id']+'.json');psha=put(path,s.capture_plan_value(row,ass,bundle))
        plans[row['fold']]=(path,psha,row)
    row=plans['train'][2];p,psha,_=plans['train']
    args=SimpleNamespace(registry=rp,registry_sha256=rsha,source_bundle=bp,source_bundle_sha256=bsha,
        capture_plan=p,capture_plan_sha256=psha,shard_id=row['shard_id'],helper_sha256=HELPER_SHA256,helper=repo/'fake-helper.exe',
        max_seconds=14,execute_whole_run_native=True,worker_parent=None,worker_token=None,worker_input_tick=None)
    return SimpleNamespace(repo=repo,registry=registry,bundle=bundle,plans=plans,args=args)


def load(args):
    return shard.load_contract(args.registry,args.registry_sha256,args.source_bundle,args.source_bundle_sha256,
        args.capture_plan,args.capture_plan_sha256,args.shard_id,args.helper_sha256)


def test_exact_registry_bound_contract_and_distinct_no_diagnostic_domain(bound):
    c=load(bound.args);a=c.assignment
    assert len(c.specs)==4 and all(s.split=='train' for s in c.specs)
    assert a.schema=='duplex_wgc_p2_whole_run_fold_assignment_v2' and a.diagnostic_only is False and a.run_id==bound.plans['train'][2]['run_id']
    assert c.output==bound.repo/'artifacts/duplex'/shard.SHARD_ROOT_NAME/a.registry_id/a.shard_id
    assert c.stage_context['diagnostic_only'] and c.pulse_context['diagnostic_only']
    shard.check_contract(c,c.output,c.specs,HELPER_SHA256,c.stage_context,c.pulse_context,14)
    current=context(a.run_id,HELPER_SHA256,a)
    assert current['schema_version']==3 and current['domain']==shard.DOMAIN and current['diagnostic_only'] is False
    assert current['shard_assignment']==a.json() and current['training_admissible'] is False and current['causal_transition_pairs']==current['receipt_pairs']==0
    old=context('demo',HELPER_SHA256);assert old['schema_version']==2 and old['domain']!=shard.DOMAIN and 'shard_assignment' not in old
    p,psha,row=bound.plans['val'];args=SimpleNamespace(**vars(bound.args));args.capture_plan=p;args.capture_plan_sha256=psha;args.shard_id=row['shard_id']
    val=load(args);assert val.assignment.whole_run_fold=='val' and all(s.split=='val' for s in val.specs) and val.assignment.run_id!=a.run_id


@pytest.mark.parametrize('mutation',['registry_hash','bundle_hash','plan_hash','wrong_shard','mixed_fold','old_domain','duplicate_seed','duplicate_run','missing_shard','layout_overlap','tampered_plan','helper'])
def test_acquisition_rejects_any_tampered_pinned_contract(bound,mutation):
    args=bound.args
    if mutation=='registry_hash':args.registry_sha256='a'*64
    elif mutation=='bundle_hash':args.source_bundle_sha256='a'*64
    elif mutation=='plan_hash':args.capture_plan_sha256='a'*64
    elif mutation=='wrong_shard':args.shard_id='unregistered'
    elif mutation=='helper':args.helper_sha256='a'*64
    elif mutation=='tampered_plan':
        p=json.loads(args.capture_plan.read_text(encoding='utf-8'));p['selected_specs'].reverse();args.capture_plan_sha256=put(args.capture_plan,p)
    else:
        r=bound.registry
        if mutation=='mixed_fold':r['shards'][0]['scenes'][0]['split']='val'
        elif mutation=='old_domain':r['domain']='native_singlewindow_wgc_passive_v1'
        elif mutation=='duplicate_seed':r['shards'][1]['scenes'][0]['seed']=r['shards'][0]['scenes'][0]['seed']
        elif mutation=='duplicate_run':r['shards'][1]['run_id']=r['shards'][0]['run_id']
        elif mutation=='missing_shard':r['shards'].pop()
        else:
            v=next(x for x in r['shards'] if x['fold']=='val')
            v['scenes'][0]['layout_family']=r['shards'][0]['scenes'][0]['layout_family']
        put(args.registry,r);args.registry_sha256=shard.json_digest(r)
    with pytest.raises(ValueError):load(args)


@pytest.mark.parametrize('mode',['missing','extra','changed'])
def test_exact_source_allowlist_and_bytes(bound,mode):
    assert len(shard.ACQUISITION_SOURCE_FILES)==len(set(shard.ACQUISITION_SOURCE_FILES))==24
    bundle=bound.bundle;ref=shard.ACQUISITION_SOURCE_FILES[0]
    if mode=='missing':bundle['source_sha256'].pop(ref)
    elif mode=='extra':bundle['source_sha256']['unexpected']='a'*64
    else:(bound.repo/ref).write_bytes(b'changed')
    with pytest.raises(ValueError):shard.verify_source_bundle(bundle,shard.json_digest(bundle))


def test_acquisition_route_rejects_wrong_output_scene_time_or_missing_context(bound):
    c=load(bound.args)
    variants=((c.output.with_name('other'),c.specs,c.stage_context,c.pulse_context,14),
              (c.output,tuple(reversed(c.specs)),c.stage_context,c.pulse_context,14),
              (c.output,c.specs,None,c.pulse_context,14),
              (c.output,c.specs,c.stage_context,None,14),
              (c.output,c.specs,c.stage_context,c.pulse_context,14.1))
    for output,specs,stage,pulse,budget in variants:
        with pytest.raises(ValueError):shard.check_contract(c,output,specs,HELPER_SHA256,stage,pulse,budget)


def ready(spec,g,t):
    oracle=SceneOracle(spec.scene_id,spec.app,spec.state,spec.page,spec.layout_family,spec.font_family,(TargetBox('page_flip',(5.,5.,20.,20.)),))
    dg=scene_digest(spec,oracle);return ReadyScene(g,spec,oracle,dg,witness_hex(g,dg),t,t+3.)


def frame_header(r):
    hdr=np.zeros((WITNESS_H,ARENA_W,3),np.uint8)
    for i,bit in enumerate(witness_bits(r.witness_hex)):hdr[:,i*WITNESS_CELL_W:(i+1)*WITNESS_CELL_W]=[WITNESS_ZERO,WITNESS_ONE][bit]
    return hdr


def make_writer(c):
    out=c.output;out.parent.mkdir(parents=True);a=c.assignment;run=a.run_id
    prepare_output(out,run,HELPER_SHA256,c.specs,stage_context=c.stage_context,pulse_context=c.pulse_context,shard_assignment=a)
    ledger=StageTraceLedger(out,run,HELPER_SHA256,c.capture_plan_sha256);ledger.bind_session(SESSION)
    clock=[100.];calls=[];sequence=[0]
    class FakeProvider:
        def arm(self):pass
        def close(self):pass
        def capture_ready(self,r):
            calls.append(r.generation);q=math.ceil(r.published_at*1e7);d=math.floor(r.deadline*1e7);work=d-RESERVE_TICKS
            ledger.expect(r.generation,q,d,work)
            events=[('command','E')]+[(name,edge) for name in ('item','device','pool_session','start_capture','frame_wait','surface','staging','copy_map','rgb_copy','frame_close','session_close','emit_frame') for edge in ('B','E')]
            clock[0]=r.published_at+.009
            for i,(stage,phase) in enumerate(events,1):
                sequence[0]+=1
                line=f'P0TRACE 1 {r.generation} {sequence[0]} {q+i*2500} {q} {d} {work} {stage} {phase} 0 0\n'.encode()
                ledger.accept_line(line,clock[0])
            ledger.wait_durable_emit(r.generation,1.)
            rgb=np.full((ARENA_H,ARENA_W,3),20+r.generation,np.uint8);hdr=frame_header(r)
            return WgcOwnedFrame(rgb,hdr,sha256(rgb.tobytes()).hexdigest(),sha256(hdr.tobytes()).hexdigest(),sha256(hdr.tobytes()+rgb.tobytes()).hexdigest(),
                r.witness_hex,q+40_000,q+3000,q+52_500,clock[0],run,SESSION,HELPER_SHA256,OWNER,r.generation,r.scene_digest,r.published_at,r.deadline)
    session=WgcWriterSession(FakeProvider(),out,run,HELPER_SHA256,lambda:None,threading.Event(),lambda *a:None,lambda:clock[0],
                             pulse_attestor=lambda r,p,h:attest_pulse(r,p,h,()),shard_assignment=a,shard_specs=c.specs)
    session.arm();journal=AckJournal(out,run,HELPER_SHA256,a,c.specs)
    return out,ledger,session,journal,clock,calls


@pytest.mark.parametrize('count',[4,1])
def test_schema3_assignment_present_before_capture_in_every_persisted_record(bound,count):
    c=load(bound.args);a=c.assignment;out,ledger,s,j,clock,calls=make_writer(c)
    plan=json.loads((out/'planned_manifest.json').read_text(encoding='utf-8'))
    assert plan['schema_version']==3 and plan['domain']==shard.DOMAIN and plan['shard_assignment']==a.json()
    assert plan['diagnostic_only'] is False and plan['training_admissible'] is False and 'diagnostic' not in plan
    assert not list((out/'frames').glob('*')) and not list((out/'ack_journal').glob('*'))
    accepted=[];events=[]
    for g,spec in enumerate(c.specs[:count],1):
        clock[0]=100.+g
        r=ready(spec,g,clock[0]);events.append(SceneEvent('ready_published',g,r.published_at))
        ack=s.persist(r);assert ack.shard_assignment==a;clock[0]+=.01
        item=AcceptedScene(r,ack,clock[0]);accepted.append(item);events.append(SceneEvent('ack_accepted',g,clock[0]));j.flush(tuple(accepted))
    events.append(SceneEvent('complete' if count==4 else 'abort',count,clock[0]+.001))
    ledger.finish(True);(out/TRACE_FILE).write_bytes(b'')
    final=write_result(out,a.run_id,HELPER_SHA256,c.specs,CollectionResult(count==4,'' if count==4 else 'mock stop',tuple(accepted),tuple(events)),
        j,stage_context=c.stage_context,pulse_context=c.pulse_context,shard_assignment=a)
    assert final['complete']==(count==4) and final['accepted_count']==count and final['training_admissible'] is False and final['diagnostic_only'] is False
    assert final['shard_assignment']==a.json() and final['train_frames']==count and final['val_frames']==0
    assert calls==list(range(1,count+1))
    for row in final['accepted_frames']:
        assert row['shard_assignment']==a.json() and row['training_admissible'] is False and row['spec']['split']=='train'
        ack=json.loads((out/row['ack_journal_ref']).read_text(encoding='utf-8'))
        assert ack['schema_version']==3 and ack['shard_assignment']==a.json() and ack['accepted']['shard_assignment']==a.json() and ack['training_admissible'] is False and ack['accepted']['training_admissible'] is False
        with np.load(out/row['frame_ref'],allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            assert meta['schema_version']==3 and meta['domain']==shard.DOMAIN and meta['shard_assignment']==a.json() and meta['diagnostic_only'] is False and meta['training_admissible'] is False
            assert meta['header_pulse_observation']['pulse_id']==0


def test_wrong_ready_rejected_before_capture_and_poisoned_no_retry(bound):
    c=load(bound.args);out,l,s,j,clock,calls=make_writer(c)
    r=ready(c.specs[1],1,clock[0])
    with pytest.raises(ValueError):s.persist(r)
    assert not calls and not list((out/'frames').glob('*'))
    with pytest.raises(ValueError):s.persist(ready(c.specs[0],1,clock[0]))
    l.finish(True)


def test_cannot_relabel_acquisition_ack_into_old_or_wrong_journal(bound):
    c=load(bound.args);out,l,s,j,clock,calls=make_writer(c);r=ready(c.specs[0],1,clock[0]);a=s.persist(r);item=AcceptedScene(r,a,clock[0]+.01)
    wrong=AckJournal(out,c.assignment.run_id,HELPER_SHA256)
    with pytest.raises(ValueError):wrong.flush((item,))
    with pytest.raises(ValueError):j.flush((AcceptedScene(r,replace(a,shard_assignment=None),clock[0]+.01),))
    assert not list((out/'ack_journal').glob('*'))
    with pytest.raises(ValueError):write_result(out,c.assignment.run_id,HELPER_SHA256,c.specs,CollectionResult(False,'abort',(),()),j)
    l.finish(True)


def test_assignment_cannot_omit_p2_or_adopt_diagnostic(bound):
    c=load(bound.args);p=c.output;p.parent.mkdir(parents=True)
    with pytest.raises(ValueError):prepare_output(p,c.assignment.run_id,HELPER_SHA256,c.specs,shard_assignment=c.assignment)
    with pytest.raises(ValueError):WgcWriterSession(object(),p,c.assignment.run_id,HELPER_SHA256,lambda:None,threading.Event(),lambda *a:None,
                                                   shard_assignment=c.assignment,shard_specs=c.specs)
    assert not p.exists()


@pytest.mark.skipif(os.name!='nt',reason='Windows supervisor contract, fake child')
def test_separate_supervisor_reserves_exact_id_and_never_retries(bound,monkeypatch):
    import openskydive.duplex.passive_scene_wgc_shard_tk as route
    c=load(bound.args);calls=[]
    monkeypatch.setattr(route,'verified_helper',lambda *a:bound.args.helper)
    monkeypatch.setattr(route,'input_preflight',lambda tick=None:123 if tick is None else tick)
    def child(cmd,**opts):calls.append((cmd,opts));return object()
    monkeypatch.setattr(route.subprocess,'Popen',child);monkeypatch.setattr(route,'wait_owned_child',lambda p,t:(2,False))
    args=bound.args
    rc,timed,path=route.run_supervised_shard(args);assert (rc,timed,path)==(2,False,c.output)
    cmd,opts=calls[0]
    assert '--execute-whole-run-native' in cmd and '--shard-id' in cmd and '--worker-input-tick' in cmd
    assert cmd[cmd.index('--shard-id')+1]==c.assignment.shard_id and cmd[cmd.index('--worker-input-tick')+1]=='123'
    assert opts['env']['CUDA_VISIBLE_DEVICES']=='-1'
    assert c.output.with_name(c.output.name+'.supervisor.log').is_file()
    with pytest.raises(FileExistsError):route.run_supervised_shard(args)
    assert len(calls)==1


def test_worker_requires_exact_parent_token_and_latched_tick(bound,monkeypatch):
    import openskydive.duplex.passive_scene_wgc_shard_tk as route
    c=load(bound.args);c.output.parent.mkdir(parents=True)
    c.output.with_name(c.output.name+'.supervisor.log').write_bytes(b'')
    a=bound.args;a.worker_parent=os.getppid();a.worker_token='private-mock';a.worker_input_tick=123
    seen=[]
    monkeypatch.setattr(route,'input_preflight',lambda tick=None:tick)
    monkeypatch.setattr(route,'run_wgc_native',lambda *args,**kwargs:seen.append((args,kwargs)) or {'complete':False})
    with pytest.raises(ValueError):route.run_shard_worker(a)
    monkeypatch.setenv('OPENSKYDIVE_WGC_SHARD_TOKEN','private-mock')
    assert route.run_shard_worker(a)=={'complete':False}
    args,kwargs=seen[0]
    assert args[0]==c.output and kwargs['shard_contract']==c and kwargs['expected_input_tick']==123
    with pytest.raises(ValueError):route.run_shard_worker(a)



def test_core_revalidates_external_pins_after_contract_loaded(bound):
    c=load(bound.args)
    ref=shard.ACQUISITION_SOURCE_FILES[0]
    (bound.repo/ref).write_bytes(b'changed after parent validation')
    with pytest.raises(ValueError,match='source pin mismatch'):
        shard.check_contract(c,c.output,c.specs,HELPER_SHA256,c.stage_context,c.pulse_context,14)


def test_forged_contract_external_path_cannot_fake_pin(bound):
    c=load(bound.args)
    altered=replace(c,registry_path=bound.args.capture_plan)
    with pytest.raises(ValueError):
        shard.check_contract(altered,c.output,c.specs,HELPER_SHA256,c.stage_context,c.pulse_context,14)


def test_draft_raw_pin_and_historical_exclusions_are_immutable(bound):
    c=load(bound.args)
    draft=bound.repo/shard.DRAFT_PATH
    draft.write_bytes(draft.read_bytes()+b' ')
    with pytest.raises(ValueError,match='immutable reviewed draft'):
        shard.check_contract(c,c.output,c.specs,HELPER_SHA256,c.stage_context,c.pulse_context,14)


@pytest.mark.parametrize('field,value',[('page',True),('theme',False),('slider_value',47.0),('seed',True),('toggles',[1,False,True])])
def test_acquisition_scene_types_fail_before_gui(bound,field,value):
    spec=dict(bound.registry['shards'][0]['scenes'][0]);spec[field]=value
    with pytest.raises(ValueError):shard.spec_from(spec)



def test_exact_ordinary_reserved_supervisor_log_required(bound):
    c=load(bound.args);log=c.output.with_name(c.output.name+'.supervisor.log')
    with pytest.raises(FileNotFoundError):shard.check_reserved_log(c)
    log.parent.mkdir(parents=True);log.mkdir()
    with pytest.raises(ValueError):shard.check_reserved_log(c)
    log.rmdir();log.write_bytes(b'')
    shard.check_reserved_log(c)


@pytest.mark.parametrize('mutation',['wrong_count','missing_terminal','wrong_stage','sequence'])
def test_acquisition_complete_needs_all_four_exact_stage_terminals(bound,mutation):
    c=load(bound.args);a=c.assignment;out,ledger,s,j,clock,calls=make_writer(c);accepted=[];events=[]
    for g,spec in enumerate(c.specs,1):
        clock[0]=100.+g;r=ready(spec,g,clock[0]);events.append(SceneEvent('ready_published',g,r.published_at))
        ack=s.persist(r);clock[0]+=.01;accepted.append(AcceptedScene(r,ack,clock[0]));events.append(SceneEvent('ack_accepted',g,clock[0]))
    events.append(SceneEvent('complete',4,clock[0]+.001));ledger.finish(True);(out/TRACE_FILE).write_bytes(b'')
    stage=out/'stage_trace_manifest.json';meta=json.loads(stage.read_text(encoding='utf-8'))
    if mutation=='wrong_count':meta['generation_count']=3
    elif mutation=='missing_terminal':meta['terminal_generations'].pop()
    elif mutation=='wrong_stage':meta['terminal_generations'][2]['stage']='failure'
    else:meta['terminal_generations'][2]['sequence']=meta['terminal_generations'][1]['sequence']
    put(stage,meta)
    final=write_result(out,a.run_id,HELPER_SHA256,c.specs,CollectionResult(True,'',tuple(accepted),tuple(events)),j,
        stage_context=c.stage_context,pulse_context=c.pulse_context,shard_assignment=a)
    assert not final['complete'] and final['diagnostic_failed'] and final['training_admissible'] is False
