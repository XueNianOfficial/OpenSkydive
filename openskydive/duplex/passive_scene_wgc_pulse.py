"""Optional P2 event-triggered owned-header liveness diagnostic.

No capture, input, native call, Tk creation or disk write on import. A bounded
signal arrives only after an existing P0 ledger validates future_discard.
The GUI paints coded neutral cells outside the immutable witness samples and
semantic crop. Strict P0 frame/timestamp proof remains a prerequisite.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import queue
from typing import Callable

import numpy as np

from . import ARENA_W
from .passive_scene_runner import ReadyScene,SceneSpec,SceneOracle,TargetBox,WITNESS_H,WITNESS_CELL_W,WITNESS_ZERO,WITNESS_ONE,witness_bits,is_hash,decode_visual_witness,scene_digest
from .passive_scene_tk import TkSceneRenderer
from .wgc_owned_provider import MAX_NATIVE_FRAMES,QPC_TICKS_PER_SECOND
from .wgc_owned_stage_provider import RESERVE_TICKS

VARIANT='wgc_gui_header_pulse_p2_v1'
TRACE_FILE='header_pulse_trace.jsonl'
BLOCKS=tuple((2+10*i,1,10+10*i,5) for i in range(8))
COLORS=((32,48,64),(224,208,192))
PERIOD_MS=125
MAX_PULSES=8
TAIL_RESERVE_TICKS=2_000_000  # 200ms before original native work cutoff
TRIGGER='first_validated_future_discard_same_ready'
MAX_RECORDS=MAX_NATIVE_FRAMES*MAX_PULSES
MAX_LINE_BYTES=8192
HELPER_SHA256='75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029'
SOURCE_FILES=(
    'tools/native_wgc_helper/wgc_owned_helper.cpp','tools/native_wgc_helper/stage_trace_policy.h',
    'tools/native_wgc_helper/stage_trace_policy_test.cpp','tools/native_wgc_helper/build.ps1',
    'tools/native_wgc_helper/strict_qpc_policy.h','tools/native_wgc_helper/strict_qpc_policy_test.cpp',
    'openskydive/duplex/wgc_owned_provider.py','openskydive/duplex/wgc_owned_stage_provider.py',
    'openskydive/duplex/passive_scene_wgc.py','openskydive/duplex/passive_scene_wgc_tk.py',
    'openskydive/duplex/__init__.py','openskydive/duplex/passive_scene_wgc_manifest.py',
    'openskydive/duplex/passive_scene_runner.py','openskydive/duplex/passive_scene_tk.py',
    'openskydive/duplex/passive_scene_capture.py','openskydive/duplex/native_guard.py',
    'openskydive/duplex/passive_scene_wgc_pulse.py','openskydive/duplex/win32_driver.py',
    'openskydive/__init__.py','openskydive/studio/__init__.py','openskydive/studio/capture.py',
    'openskydive/continuum/__init__.py',
)
TRACE_SCOPE='request_only_no_compositor_presentation_claim'


def policy()->dict:
    return {'variant':VARIANT,'trace_file':TRACE_FILE,'blocks_xyxy':[list(x) for x in BLOCKS],
            'colors_rgb':[list(x) for x in COLORS],'period_ms':PERIOD_MS,'max_pulses_per_generation':MAX_PULSES,
            'tail_reserve_100ns':TAIL_RESERVE_TICKS,'trigger':TRIGGER,'trace_scope':TRACE_SCOPE,'diagnostic_only':True,'training_admissible':False}


def pulse_plan_context(stage_context:dict|None,plan_path:Path|None,enabled:bool)->dict|None:
    if stage_context is None:
        if enabled:raise ValueError('P2 requires explicit P0 stage diagnostic')
        return None
    assert plan_path is not None
    plan_bytes=plan_path.read_bytes()
    if sha256(plan_bytes).hexdigest()!=stage_context['source_plan_sha256']:raise ValueError('P2/P0 external plan changed')
    plan=json.loads(plan_bytes)
    declaration=plan.get('header_pulse_policy')
    if not enabled:
        if declaration is not None:raise ValueError('P2 plan requires explicit header pulse mode')
        return None
    if declaration!=policy() or stage_context['helper_sha256']!=HELPER_SHA256:raise ValueError('P2 fixed header pulse policy/helper mismatch')
    # The new candidate requires all externally frozen source pins at runtime.
    from . import ROOT
    pins=plan.get('source_sha256')
    if not isinstance(pins,dict) or set(pins)!=set(SOURCE_FILES):raise ValueError('P2 exact source-pin allowlist mismatch')
    for ref,digest in pins.items():
        if not isinstance(ref,str) or not is_hash(digest):raise ValueError('P2 malformed source pin')
        source=(ROOT/ref).resolve(strict=True)
        if not source.is_relative_to(ROOT.resolve()) or not source.is_file() or sha256(source.read_bytes()).hexdigest()!=digest:
            raise ValueError('P2 source pin mismatch')
    return validate_context(stage_context,{'source_plan_sha256':stage_context['source_plan_sha256'],
        'helper_sha256':stage_context['helper_sha256'],**policy()})


def validate_context(stage_context:dict|None,pulse_context:dict|None)->dict|None:
    if pulse_context is None:return None
    if stage_context is None or stage_context['helper_sha256']!=HELPER_SHA256 or pulse_context!={'source_plan_sha256':stage_context['source_plan_sha256'],
            'helper_sha256':stage_context['helper_sha256'],**policy()}:
        raise ValueError('Malformed isolated P2 diagnostic context')
    return pulse_context


def bits_for(pulse_id:int)->tuple[int,...]:
    """Eight neutral cells are an active magic and distance-four codebook."""
    if type(pulse_id) is not int or not 1<=pulse_id<=MAX_PULSES:raise ValueError('Invalid P2 pulse ID')
    return tuple(((pulse_id-1)&i).bit_count()&1 for i in range(8))


def _matches(patch:np.ndarray,color:tuple[int,int,int])->bool:
    return bool(np.all(np.max(np.abs(patch.astype(np.int16)-np.asarray(color,dtype=np.int16)),axis=-1)<=24))


def decode_pulse_header(header:np.ndarray,expected_witness:str)->int:
    if not isinstance(header,np.ndarray) or header.shape!=(WITNESS_H,ARENA_W,3) or header.dtype!=np.uint8:
        raise ValueError('Invalid P2 owned header')
    if decode_visual_witness(header)!=expected_witness:raise ValueError('P2 changed immutable witness')
    original=witness_bits(expected_witness);active=[];baseline=True
    for x0,y0,x1,y1 in BLOCKS:
        patch=header[y0+1:y1-1,x0+2:x1-2]
        # A block never crosses a 20px marker-cell boundary (8px wide).
        assert x0//WITNESS_CELL_W==(x1-1)//WITNESS_CELL_W
        old=(WITNESS_ZERO,WITNESS_ONE)[original[x0//WITNESS_CELL_W]]
        baseline &= _matches(patch,old)
        matches=[i for i,c in enumerate(COLORS) if _matches(patch,c)]
        active.append(matches[0] if len(matches)==1 else -1)
    if baseline:return 0
    if -1 in active:raise ValueError('Mixed/unrecognized P2 header pulse')
    for index in range(1,MAX_PULSES+1):
        if tuple(active)==bits_for(index):return index
    raise ValueError('Invalid P2 header pulse checksum')


@dataclass(frozen=True)
class PulseRequest:
    schema_version:int
    run_id:str
    session_id:str
    helper_sha256:str
    generation:int
    pulse_id:int
    scene_digest:str
    ready_spec:SceneSpec
    ready_oracle:SceneOracle
    ready_qpc_100ns:int
    deadline_qpc_100ns:int
    work_deadline_qpc_100ns:int
    trigger_sequence:int
    trigger_qpc_100ns:int
    rejected_frame_qpc_100ns:int
    rejected_capture_end_qpc_100ns:int
    requested_at:float
    requested_qpc_100ns:int
    bits:tuple[int,...]


def encode_request_line(request:PulseRequest)->str:
    if not isinstance(request,PulseRequest):raise ValueError('P2 invalid request record')
    line=json.dumps(asdict(request),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    if len(line.encode('utf-8'))>MAX_LINE_BYTES:raise ValueError('P2 individual trace line cap')
    return line


class FutureDiscardInbox:
    """Single-reader producer, bounded nonblocking GUI consumer; first per gen."""
    def __init__(self):self._queue=queue.Queue(maxsize=MAX_NATIVE_FRAMES);self._seen=set()
    def notify(self,row:dict)->None:
        gen=row.get('generation')
        if (row.get('stage'),row.get('phase'))!=('future_discard','X') or type(gen) is not int or not 1<=gen<=MAX_NATIVE_FRAMES:
            raise ValueError('P2 unexpected discard signal')
        if gen in self._seen:return
        self._queue.put_nowait(dict(row));self._seen.add(gen)
    def take(self)->dict|None:
        try:return self._queue.get_nowait()
        except queue.Empty:return None


def validate_trigger(ready:ReadyScene,row:dict,run_id:str,helper_sha256:str)->None:
    expected_ready=math.ceil(ready.published_at*QPC_TICKS_PER_SECOND);deadline=math.floor(ready.deadline*QPC_TICKS_PER_SECOND);work=deadline-RESERVE_TICKS
    if (row.get('generation')!=ready.generation or row.get('run_id')!=run_id or row.get('helper_sha256')!=helper_sha256
        or (row.get('stage'),row.get('phase'))!=('future_discard','X') or not isinstance(row.get('session_id'),str)
        or len(row['session_id'])!=32 or any(c not in '0123456789abcdef' for c in row['session_id'])
        or (row.get('ready_qpc_100ns'),row.get('deadline_qpc_100ns'),row.get('work_deadline_qpc_100ns'))!=(expected_ready,deadline,work)
        or any(type(row.get(k)) is not int for k in ('sequence','qpc_100ns','arg0','arg1'))
        or not 0<row['sequence'] or not expected_ready<=row['arg1']<row['arg0'] or not row['arg1']<=row['qpc_100ns']<=deadline
        or type(row.get('parent_received_at')) not in (float,int) or not math.isfinite(row['parent_received_at'])
        or not row['qpc_100ns']<=math.ceil(row['parent_received_at']*QPC_TICKS_PER_SECOND)<=deadline):
        raise ValueError('P2 discard is not bound to immutable READY / exact trace identity')


class PulsePump:
    """GUI-thread only. Pump after ordinary ACK handling; no extra timer/IO."""
    def __init__(self,run_id:str,helper_sha256:str,inbox:FutureDiscardInbox,now:Callable[[],float],
                 current_ready:Callable[[],ReadyScene|None],live:Callable[[],bool],
                 guard:Callable[[],None],paint:Callable[[ReadyScene,int],None]):
        self.run_id,self.helper_sha256,self.inbox,self.now=run_id,helper_sha256,inbox,now
        self.current_ready,self.live,self.guard,self.paint=current_ready,live,guard,paint
        self.active=None;self.trigger=None;self.pulse_id=0;self.next_at=0.;self.records:list[PulseRequest]=[]
    def clear(self):
        self.active=None;self.trigger=None;self.pulse_id=0;self.next_at=0.
    def pump(self)->None:
        ready=self.current_ready()
        if self.active is not ready:self.clear()
        signal=self.inbox.take()
        if signal is not None:
            if ready is None or signal['generation']<ready.generation:
                pass  # delayed already accepted/canceled generation never mutates pixels
            elif signal['generation']>ready.generation:raise ValueError('P2 future-generation signal')
            else:
                validate_trigger(ready,signal,self.run_id,self.helper_sha256)
                if self.active is not None:raise ValueError('Duplicate P2 trigger')
                self.active,self.trigger=ready,signal
                # A new owned paint only. Never wait to re-label a discarded frame.
                self.next_at=max(self.now(),(signal['arg0']+1)/QPC_TICKS_PER_SECOND)
        if self.active is None:return
        assert ready is not None and self.trigger is not None
        if not self.live() or self.current_ready() is not ready:
            self.clear();return
        t=self.now();cutoff=(self.trigger['work_deadline_qpc_100ns']-TAIL_RESERVE_TICKS)/QPC_TICKS_PER_SECOND
        if t>=cutoff or self.pulse_id>=MAX_PULSES:
            self.clear();return
        if t<self.next_at:return
        self.guard()
        t=self.now();q=math.ceil(t*QPC_TICKS_PER_SECOND)
        if not self.live() or self.current_ready() is not ready:
            self.clear();return
        if t>=cutoff or q>=self.trigger['work_deadline_qpc_100ns']-TAIL_RESERVE_TICKS:
            self.clear();return
        if len(self.records)>=MAX_RECORDS:raise ValueError('P2 trace request cap')
        self.pulse_id+=1;tr=self.trigger
        request=PulseRequest(1,self.run_id,tr['session_id'],self.helper_sha256,ready.generation,self.pulse_id,ready.scene_digest,ready.spec,ready.oracle,
            tr['ready_qpc_100ns'],tr['deadline_qpc_100ns'],tr['work_deadline_qpc_100ns'],tr['sequence'],tr['qpc_100ns'],
            tr['arg0'],tr['arg1'],t,q,bits_for(self.pulse_id))
        # Before any paint: a worker may observe actual pixels concurrently.
        # An issuance timestamp is not a compositor-presentation timestamp.
        self.records.append(request)
        self.paint(ready,self.pulse_id)
        after=self.now()
        if after<t or after>=cutoff or not self.live():raise ValueError('P2 paint crossed live work boundary')
        self.next_at=after+PERIOD_MS/1000


def attest_pulse(ready:ReadyScene,proof,header:np.ndarray,requests:tuple[PulseRequest,...])->dict:
    pulse_id=decode_pulse_header(header,ready.witness_hex);frame=proof.qpc_frame_100ns
    result={'pulse_id':pulse_id,'requested_qpc_100ns':None,'trigger_sequence':None,'frame_qpc_100ns':frame,'post_discard_pulse_correlated':False}
    if pulse_id==0:return result
    candidates=[r for r in requests if r.generation==ready.generation and r.pulse_id==pulse_id]
    if len(candidates)!=1:raise ValueError('P2 actual positive pulse was not uniquely issued')
    r=candidates[0]
    if (r.run_id,r.session_id,r.helper_sha256,r.scene_digest)!=(proof.run_id,proof.session_id,proof.helper_sha256,ready.scene_digest) or (
        not r.ready_qpc_100ns<=r.rejected_capture_end_qpc_100ns<r.rejected_frame_qpc_100ns<r.requested_qpc_100ns<=frame<=proof.qpc_capture_end_100ns
        or (r.ready_spec,r.ready_oracle)!=(ready.spec,ready.oracle) or r.bits!=bits_for(pulse_id)):
        raise ValueError('P2 actual pulse not bound to new strict frame / request')
    return dict(result,requested_qpc_100ns=r.requested_qpc_100ns,trigger_sequence=r.trigger_sequence,post_discard_pulse_correlated=True)


class PulseTkSceneRenderer(TkSceneRenderer):
    """Opt-in; prebuild hidden own marker cells, no semantic widget redraw."""
    def apply(self,spec):
        super().apply(spec);self._pulse_items=()
    def witness(self,bits):
        super().witness(bits)
        self._pulse_items=tuple(self.marker.create_rectangle(*r,fill='#203040',outline='',width=0,state='hidden') for r in BLOCKS)
    def pulse(self,ready:ReadyScene,pulse_id:int):
        if self.spec is not ready.spec or len(self._pulse_items)!=len(BLOCKS):raise ValueError('P2 stale renderer generation')
        for item,bit in zip(self._pulse_items,bits_for(pulse_id)):
            self.marker.itemconfigure(item,fill='#%02x%02x%02x'%COLORS[bit],state='normal')


def trace_summary(output:Path,run_id:str,ctx:dict,expected_count:int,result,specs:tuple[SceneSpec,...])->dict:
    """Final bounded durable sideband verification; old ACK logic untouched."""
    raw=(output/TRACE_FILE).read_bytes()
    if len(raw)>MAX_RECORDS*MAX_LINE_BYTES or not 0<=expected_count<=MAX_RECORDS:raise ValueError('P2 trace size/count cap')
    lines=raw.splitlines()
    if any(len(line)>MAX_LINE_BYTES for line in lines):raise ValueError('P2 individual trace line cap')
    records=[json.loads(line) for line in lines]
    if len(records)!=expected_count:raise ValueError('P2 missing durable request records')
    native_rows={x['sequence']:x for x in (json.loads(line) for line in (output/'native_stage_trace.jsonl').read_bytes().splitlines())}
    emitted={};ready_events={e.generation:e.at for e in result.events if e.kind=='ready_published'}
    terminal={e.generation:e.at for e in result.events if e.kind in ('ack_accepted','abort')}
    accepted={a.ready.generation:a.ready for a in result.accepted}
    last_at=-1.;last_generation=0
    for row in records:
        spec=row['ready_spec'];oracle=row['ready_oracle']
        spec=SceneSpec(**{**spec,'toggles':tuple(spec['toggles'])})
        oracle=SceneOracle(**{**oracle,'targets':tuple(TargetBox(t['name'],tuple(t['xyxy'])) for t in oracle['targets']),'content_size':tuple(oracle['content_size'])})
        r=PulseRequest(**{**row,'ready_spec':spec,'ready_oracle':oracle,'bits':tuple(row['bits'])})
        tr=native_rows[r.trigger_sequence]
        if (r.schema_version!=1 or r.run_id!=run_id or r.helper_sha256!=ctx['helper_sha256'] or not is_hash(r.scene_digest)
            or (tr['run_id'],tr['session_id'],tr['helper_sha256'],tr['generation'],tr['stage'],tr['phase'])!=(r.run_id,r.session_id,r.helper_sha256,r.generation,'future_discard','X')
            or (tr['qpc_100ns'],tr['ready_qpc_100ns'],tr['deadline_qpc_100ns'],tr['work_deadline_qpc_100ns'],tr['arg0'],tr['arg1'])!=(
                r.trigger_qpc_100ns,r.ready_qpc_100ns,r.deadline_qpc_100ns,r.work_deadline_qpc_100ns,r.rejected_frame_qpc_100ns,r.rejected_capture_end_qpc_100ns)
            or not math.isfinite(r.requested_at) or r.requested_at<last_at or r.requested_qpc_100ns!=math.ceil(r.requested_at*QPC_TICKS_PER_SECOND)
            or not r.ready_qpc_100ns<=r.rejected_capture_end_qpc_100ns<r.rejected_frame_qpc_100ns<r.requested_qpc_100ns<r.work_deadline_qpc_100ns-TAIL_RESERVE_TICKS
            or not last_generation<=r.generation<=len(specs) or r.ready_spec!=specs[r.generation-1] or scene_digest(r.ready_spec,r.ready_oracle)!=r.scene_digest
            or r.requested_at<tr['parent_received_at'] or r.requested_at<ready_events[r.generation]
            or r.requested_at>=terminal.get(r.generation,r.deadline_qpc_100ns/QPC_TICKS_PER_SECOND)
            or r.bits!=bits_for(r.pulse_id)):
            raise ValueError('P2 request sideband chronology or identity mismatch')
        old=emitted.get(r.generation)
        if r.pulse_id!=(old.pulse_id+1 if old else 1) or old and (r.trigger_sequence!=old.trigger_sequence or r.scene_digest!=old.scene_digest or
              r.requested_at+1e-7<old.requested_at+PERIOD_MS/1000):raise ValueError('P2 duplicate/nonspaced request')
        if r.generation in accepted and (accepted[r.generation].scene_digest,accepted[r.generation].spec,accepted[r.generation].oracle)!=(r.scene_digest,r.ready_spec,r.ready_oracle):raise ValueError('P2 accepted READY digest mismatch')
        first=min(x['sequence'] for x in native_rows.values() if x['generation']==r.generation and x['stage']=='future_discard')
        if r.trigger_sequence!=first:raise ValueError('P2 pulse did not bind first discard')
        emitted[r.generation]=r;last_at=r.requested_at;last_generation=r.generation
    return {'sha256':sha256(raw).hexdigest(),'record_count':len(records),'durable_count':len(records)}
