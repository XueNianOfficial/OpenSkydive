"""CPU-only fake WGC writer + controller/journal contract integration."""
from dataclasses import replace
from hashlib import sha256
import heapq,itertools,json,math,threading
import numpy as np
import pytest

from openskydive.duplex.passive_scene_runner import (
    ARENA_H,ARENA_W,WITNESS_H,WITNESS_ZERO,WITNESS_ONE,WITNESS_CELL_W,
    AcceptedScene,CollectionResult,PassiveController,ReadyScene,SceneOracle,TargetBox,
    manifest_scenes,scene_digest,witness_hex,witness_bits,
)
from openskydive.duplex.wgc_owned_provider import WgcOwnedFrame,WindowAttestation,HELPNAME
from openskydive.duplex.passive_scene_wgc import (
    DOMAIN,BACKEND,AckJournal,WgcWriterSession,prepare_output,write_result,
)
from openskydive.duplex.passive_scene_wgc_tk import journal_gate,verified_helper

RUN='1234567890abcdef'*2; HELPER='a'*64; SESSION='b'*32
OWNER=WindowAttestation(10,20,30,40,80,56,960,624,500)

class Clock:
    def __init__(self):self.t=100.;self.q=[];self.counter=itertools.count()
    def now(self):return self.t
    def after(self,ms,fn):heapq.heappush(self.q,(self.t+ms/1000,next(self.counter),fn))
    def run(self,done):
        for _ in range(10000):
            if done():return
            assert self.q
            due,_,fn=heapq.heappop(self.q);self.t=max(self.t,due);fn()
        raise AssertionError('fake scheduler failed to finish')

class Renderer:
    def __init__(self,clock):self.clock=clock;self.current=None;self.marker=None;self.applied=[]
    def apply(self,spec):self.current=spec;self.marker=None;self.applied.append((spec.scene_id,self.clock.now()))
    def oracle(self,spec):
        assert self.current==spec
        return SceneOracle(spec.scene_id,spec.app,spec.state,spec.page,spec.layout_family,spec.font_family,
                           (TargetBox('page_flip',(40.,50.,72.,80.)),))
    def witness(self,bits):self.marker=tuple(bits)

class Provider:
    def __init__(self,clock,renderer,mutate=lambda frame:frame):self.clock=clock;self.renderer=renderer;self.mutate=mutate;self.arms=0;self.closes=0;self.calls=[]
    def arm(self):self.arms+=1
    def close(self):self.closes+=1
    def capture_ready(self,ready):
        self.calls.append(ready.generation);assert self.renderer.current==ready.spec
        rgb=np.full((ARENA_H,ARENA_W,3),ready.generation+15,dtype=np.uint8)
        hdr=np.zeros((WITNESS_H,ARENA_W,3),dtype=np.uint8)
        for i,bit in enumerate(self.renderer.marker):hdr[:,i*WITNESS_CELL_W:(i+1)*WITNESS_CELL_W]=WITNESS_ONE if bit else WITNESS_ZERO
        start=math.ceil(self.clock.now()*1e7);self.clock.t+=.004;end=math.floor(self.clock.now()*1e7)-5
        frame=WgcOwnedFrame(rgb,hdr,sha256(rgb.tobytes()).hexdigest(),sha256(hdr.tobytes()).hexdigest(),sha256(hdr.tobytes()+rgb.tobytes()).hexdigest(),
                          ready.witness_hex,start+5,start,end,self.clock.now(),RUN,SESSION,HELPER,OWNER,ready.generation,ready.scene_digest,ready.published_at,ready.deadline)
        return self.mutate(frame)


def ready_for(spec,renderer,clock,g=1):
    renderer.apply(spec);oracle=renderer.oracle(spec);digest=scene_digest(spec,oracle);mark=witness_hex(g,digest);renderer.witness(witness_bits(mark))
    return ReadyScene(g,spec,oracle,digest,mark,clock.now(),clock.now()+3)


def make(tmp_path,mutate=lambda frame:frame,live=lambda:None):
    specs=manifest_scenes(2,2);output=tmp_path/'wgc';prepare_output(output,RUN,HELPER,specs)
    clock=Clock();renderer=Renderer(clock);provider=Provider(clock,renderer,mutate);events=[]
    session=WgcWriterSession(provider,output,RUN,HELPER,live,threading.Event(),lambda *a:events.append(a),clock.now);session.arm()
    return specs,output,clock,renderer,provider,session,events


def test_fake_provider_four_generation_fsm_and_durable_journal_before_advance(tmp_path):
    specs,output,clock,renderer,provider,session,status=make(tmp_path);journal=AckJournal(output,RUN,HELPER)
    messages=[];finished=[];durable=[0];waits=[];controller=None
    def schedule(delay,callback):
        def turn():
            decision=journal_gate(controller.phase,tuple(controller.accepted),durable[0],clock.now())
            if decision=='wait':waits.append((controller.index,clock.now()));clock.after(10,turn);return
            assert decision=='advance';callback()
        clock.after(delay,turn)
    def publish(ready):clock.after(2,lambda:messages.append(session.persist(ready)))
    def get():return messages.pop(0) if messages else None
    controller=PassiveController(specs,schedule,clock.now,renderer,publish,get,lambda:True,finished.append)
    def journal_poll():
        journal.flush(tuple(controller.accepted));durable[0]=len(journal.rows())
        if not finished:clock.after(80,journal_poll)
    controller.start();clock.after(80,journal_poll);clock.run(lambda:bool(finished));session.close()
    assert finished[0].complete and len(finished[0].accepted)==durable[0]==4 and waits
    assert provider.arms==provider.closes==1 and provider.calls==[1,2,3,4]
    result=write_result(output,RUN,HELPER,specs,finished[0],journal)
    assert result['complete'] and not result['training_admissible'] and result['domain']==DOMAIN and result['capture_backend']==BACKEND
    assert result['accepted_count']==result['ack_journal_count']==4
    for i,row in enumerate(result['accepted_frames'],1):
        assert row['generation']==row['wgc']['ready_generation']==i
        assert row['wgc']['helper_sha256']==HELPER and row['wgc']['session_id']==SESSION
        path=output/row['ack_journal_ref'];assert sha256(path.read_bytes()).hexdigest()==row['ack_journal_sha256']
        record=json.loads(path.read_text(encoding='utf-8'))['accepted'];assert record=={k:v for k,v in json.loads(json.dumps(row)).items() if k not in ('ack_journal_ref','ack_journal_sha256')}
        with np.load(output/row['frame_ref'],allow_pickle=False) as z:
            meta=json.loads(str(z['meta']));assert meta['wgc']==record['wgc'];assert meta['domain']==DOMAIN
            assert sha256(z['witness_rgb'].tobytes()+z['rgb'].tobytes()).hexdigest()==row['wgc']['full_rgb_sha256']


def test_candidate_without_gui_ack_never_journaled_or_admitted(tmp_path):
    specs,out,c,r,p,s,_=make(tmp_path);ready=ready_for(specs[0],r,c);ack=s.persist(ready)
    assert (out/ack.frame_ref).is_file();journal=AckJournal(out,RUN,HELPER)
    outcome=write_result(out,RUN,HELPER,specs,CollectionResult(False,'aborted',(),()),journal)
    assert not outcome['complete'] and not outcome['training_admissible'] and outcome['accepted_count']==0
    assert not list((out/'ack_journal').glob('*.json'))


def test_durable_partial_journal_does_not_promote_incomplete(tmp_path):
    specs,out,c,r,p,s,_=make(tmp_path);r1=ready_for(specs[0],r,c);a1=s.persist(r1);c.t+=.01
    item=AcceptedScene(r1,a1,c.now());j=AckJournal(out,RUN,HELPER);j.flush((item,));j.flush(())
    assert len(j.rows())==1 and (out/'ack_journal/generation-00001.json').is_file()
    r2=ready_for(specs[1],r,c,2);a2=s.persist(r2);assert (out/a2.frame_ref).is_file()
    outcome=write_result(out,RUN,HELPER,specs,CollectionResult(False,'deadline',(item,),()),j)
    assert not outcome['complete'] and not outcome['training_admissible'] and outcome['accepted_count']==1
    assert not (out/'ack_journal/generation-00002.json').exists()


@pytest.mark.parametrize('mutate',[
    lambda f:replace(f,run_id='wrong'),lambda f:replace(f,helper_sha256='c'*64),
    lambda f:replace(f,session_id='not-uuid'),lambda f:replace(f,capture_backend='owned_hwnd_printwindow'),
    lambda f:replace(f,ready_generation=f.ready_generation+1),lambda f:replace(f,ready_digest='c'*64),
    lambda f:replace(f,owner=replace(f.owner,top=55)),lambda f:replace(f,file_sha256='c'*64),
    lambda f:replace(f,qpc_frame_100ns=0),lambda f:replace(f,qpc_capture_end_100ns=f.qpc_capture_start_100ns),
    lambda f:replace(f,received_at=f.ready_deadline),lambda f:replace(f,rgb_sha256='c'*64),
    lambda f:replace(f,witness_rgb=np.zeros_like(f.witness_rgb)),lambda f:replace(f,full_rgb_sha256='c'*64),
])
def test_invalid_wgc_proof_poisoned_no_candidate_or_retry(tmp_path,mutate):
    specs,out,c,r,p,s,_=make(tmp_path,mutate);ready=ready_for(specs[0],r,c)
    with pytest.raises(ValueError):s.persist(ready)
    assert not list((out/'frames').iterdir())
    with pytest.raises(ValueError,match='may not be retried'):s.persist(ready)
    assert len(p.calls)==1


def test_duplicate_ready_and_foreign_session_rejected(tmp_path):
    specs,out,c,r,p,s,_=make(tmp_path);ready=ready_for(specs[0],r,c);s.persist(ready)
    with pytest.raises(ValueError,match='strict next'):s.persist(ready)
    assert p.calls==[1]
    other=tmp_path/'other';other.mkdir();specs,out,c,r,p,s,_=make(other)
    s.persist(ready_for(specs[0],r,c));p.mutate=lambda f:replace(f,session_id='c'*32)
    with pytest.raises(ValueError,match='changed owner/session'):s.persist(ready_for(specs[1],r,c,2))
    assert len(list((out/'frames').glob('*.npz')))==1


def test_gate_timeout_and_invalid_count():
    class Item:accepted_at=100.
    items=(Item(),)
    assert journal_gate('waiting_ack',items,0,100.1)=='advance'
    assert journal_gate('next',items,0,100.1)=='wait'
    assert journal_gate('finalize',items,0,101.5)=='timeout'
    assert journal_gate('next',items,2,100.1)=='invalid'
    assert journal_gate('next',items,1,100.1)=='advance'


def test_helper_identity_is_readonly_hash_pin(tmp_path):
    f=tmp_path/HELPNAME;f.write_bytes(b'fake helper bytes never executed');h=sha256(f.read_bytes()).hexdigest()
    assert verified_helper(f,h)==f.resolve()
    with pytest.raises(ValueError):verified_helper(f,'a'*64)
