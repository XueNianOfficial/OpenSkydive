"""Isolated WGC passive writer + durable accepted-ACK journal.

This is not the PrintWindow writer under another label. It requires the optional
exact-owned WGC provider's identity, QPC and actual-pixel proof for every READY.
No native device/session is created on import or by the offline contract tests.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
from typing import Callable, Any, TYPE_CHECKING
if TYPE_CHECKING:
    from .passive_scene_wgc_shard import ShardAssignment

import numpy as np

from . import ARENA_H, ARENA_W, ARENA_X, ARENA_Y
from .guard_diagnostics import GuardReason, failure_detail, failure_summary, guard_reason
from .passive_scene_runner import (
    FULL_H, WITNESS_H, AcceptedScene, CaptureAck, CaptureFailure, CollectionResult,
    ReadyScene, SceneSpec, canonical_json, decode_visual_witness, frame_ref, is_hash,
    oracle_arrays, scene_digest, witness_hex,
)
from .wgc_owned_provider import (
    BACKEND, INPUT_BACKEND, MAX_NATIVE_FRAMES, QPC_TICKS_PER_SECOND,
    WgcOwnedFrame, WindowAttestation, WgcQpcRejection, WgcHelperFutureTimeout,
)

DOMAIN="native_singlewindow_wgc_passive_v1"
SCHEMA_VERSION=2
TRANSFORM={"full_hwnd_size":[ARENA_W,FULL_H],"crop_xyxy":[0,WITNESS_H,ARENA_W,FULL_H],"content_size":[ARENA_W,ARENA_H]}


def _json_new(path: Path,obj: object) -> None:
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('xb') as f:
        f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode('utf-8'));f.write(b'\n');f.flush();os.fsync(f.fileno())
    if path.exists():raise FileExistsError(path)
    os.replace(tmp,path)


def context(run_id: str,helper_sha256: str,shard_assignment:ShardAssignment|None=None) -> dict:
    if not isinstance(run_id,str) or not run_id or not is_hash(helper_sha256):raise ValueError('Invalid WGC run/helper identity')
    result={"schema_version":SCHEMA_VERSION,"run_id":run_id,"domain":DOMAIN,"capture_backend":BACKEND,
            "input_backend":INPUT_BACKEND,"helper_sha256":helper_sha256,"coordinate_transform":TRANSFORM,
            "pair_provenance":"none_passive_localization","causal_transition_pairs":0,"receipt_pairs":0,
            "capture_generation_proof":"one-slot immutable READY + actual WGC marker/QPC + exact owner/provider session binding",
            "journal_policy":"Durable accepted-ACK files are diagnostic without a verified complete final manifest; incomplete runs are not training data"}
    if shard_assignment is not None:
        from .passive_scene_wgc_shard import DOMAIN as SHARD_DOMAIN,SCHEMA_VERSION as SHARD_SCHEMA,check_assignment
        check_assignment(shard_assignment,run_id,helper_sha256)
        result.update(schema_version=SHARD_SCHEMA,domain=SHARD_DOMAIN,diagnostic_only=False,training_admissible=False,shard_assignment=shard_assignment.json())
    return result


def _validate_diagnostic(specs:tuple[SceneSpec,...],diagnostic:dict|None)->None:
    if diagnostic is None:return
    from .passive_scene_wgc_manifest import DIAGNOSTIC_SOURCE_PLAN_SHA256,choose_wgc_qpc_diagnostic
    expected_specs,expected=choose_wgc_qpc_diagnostic(DIAGNOSTIC_SOURCE_PLAN_SHA256)
    if specs!=expected_specs or diagnostic!=expected:raise ValueError('Malformed fixed WGC diagnostic provenance')


def _validate_stage_context(helper_sha256:str,stage_context:dict|None)->None:
    if stage_context is None:return
    expected={"variant":"wgc_stage_p0_v1","source_plan_sha256":stage_context.get('source_plan_sha256'),
              "helper_sha256":helper_sha256,"trace_file":"native_stage_trace.jsonl","trace_manifest":"stage_trace_manifest.json",
              "diagnostic_only":True,"training_admissible":False}
    if stage_context!=expected or not is_hash(expected['source_plan_sha256']):raise ValueError('Malformed P0 stage instrumentation context')


def _validate_acquisition(run_id:str,helper_sha256:str,specs:tuple[SceneSpec,...],diagnostic:dict|None,
                          stage_context:dict|None,pulse_context:dict|None,assignment:ShardAssignment|None):
    if assignment is None:return
    from .passive_scene_wgc_shard import check_assignment
    check_assignment(assignment,run_id,helper_sha256,specs)
    if diagnostic is not None or stage_context is None or pulse_context is None:
        raise ValueError('Acquisition cannot relabel a diagnostic or omit reviewed P2 instrumentation')


def prepare_output(output: Path,run_id: str,helper_sha256: str,specs: tuple[SceneSpec,...],diagnostic:dict|None=None,stage_context:dict|None=None,pulse_context:dict|None=None,shard_assignment:ShardAssignment|None=None) -> None:
    if not 1<=len(specs)<=MAX_NATIVE_FRAMES:raise ValueError('WGC prototype frame cap')
    ctx=context(run_id,helper_sha256,shard_assignment);_validate_diagnostic(specs,diagnostic);_validate_stage_context(helper_sha256,stage_context)
    _validate_acquisition(run_id,helper_sha256,specs,diagnostic,stage_context,pulse_context,shard_assignment)
    if pulse_context is not None:
        from .passive_scene_wgc_pulse import validate_context
        validate_context(stage_context,pulse_context)
    output.mkdir(exist_ok=False);(output/'frames').mkdir();(output/'ack_journal').mkdir()
    plan={**ctx,"planned_count":len(specs),"scenes":[asdict(s) for s in specs]}
    if diagnostic is not None:plan['diagnostic']=diagnostic
    if stage_context is not None:plan['stage_instrumentation']=stage_context
    if pulse_context is not None:plan['header_pulse_instrumentation']=pulse_context
    _json_new(output/'planned_manifest.json',plan)


@dataclass(frozen=True)
class WgcProof:
    run_id: str
    session_id: str
    helper_sha256: str
    owner: WindowAttestation
    ready_generation: int
    ready_digest: str
    ready_published_at: float
    ready_deadline: float
    qpc_frame_100ns: int
    qpc_capture_start_100ns: int
    qpc_capture_end_100ns: int
    received_at: float
    witness_sha256: str
    full_rgb_sha256: str


@dataclass(frozen=True)
class WgcCaptureAck(CaptureAck):
    wgc: WgcProof
    shard_assignment:ShardAssignment|None=None


def _finite(x: object) -> bool:return type(x) in (float,int) and math.isfinite(x)


def _proof(ready: ReadyScene,frame: WgcOwnedFrame,run_id: str,helper_hash: str,now: float) -> tuple[WgcProof,np.ndarray,np.ndarray]:
    if not isinstance(frame,WgcOwnedFrame) or (frame.run_id,frame.helper_sha256,frame.capture_backend,frame.input_backend)!=(run_id,helper_hash,BACKEND,INPUT_BACKEND):
        raise ValueError('WGC provider run/backend/helper identity mismatch')
    if (not isinstance(frame.session_id,str) or len(frame.session_id)!=32 or any(c not in "0123456789abcdef" for c in frame.session_id) or
        frame.ready_generation!=ready.generation or frame.ready_digest!=ready.scene_digest or
        frame.ready_published_at!=ready.published_at or frame.ready_deadline!=ready.deadline or
        frame.witness_hex!=ready.witness_hex or frame.file_sha256 is not None):
        raise ValueError('WGC frame not bound to immutable READY')
    owner=frame.owner
    if (not isinstance(owner,WindowAttestation) or any(type(v) is not int for v in asdict(owner).values())
            or min(owner.hwnd,owner.pid,owner.tid,owner.creation_filetime)<=0 or owner.input_tick<0
            or (owner.left,owner.top,owner.width,owner.height)!=(ARENA_X,ARENA_Y-WITNESS_H,ARENA_W,FULL_H)):
        raise ValueError('Invalid exact WGC owner attestation')
    f,b,e=frame.qpc_frame_100ns,frame.qpc_capture_start_100ns,frame.qpc_capture_end_100ns
    t=frame.received_at;ready_qpc=math.ceil(ready.published_at*QPC_TICKS_PER_SECOND)
    # Strong adapter gate: no tolerance can admit a future helper timestamp.
    if (not all(type(v) is int for v in (f,b,e)) or not _finite(t) or not _finite(now)
            or not ready_qpc<=f<=e or not ready_qpc<=b<e
            or not e/QPC_TICKS_PER_SECOND<=t<=now<ready.deadline):
        raise ValueError('Invalid WGC QPC/parent timing boundary')
    rgb,hdr=frame.content_rgb,frame.witness_rgb
    if (not isinstance(rgb,np.ndarray) or not isinstance(hdr,np.ndarray) or rgb.shape!=(ARENA_H,ARENA_W,3)
            or hdr.shape!=(WITNESS_H,ARENA_W,3) or rgb.dtype!=np.uint8 or hdr.dtype!=np.uint8 or not rgb.any()):
        raise ValueError('Invalid exact WGC frame arrays')
    rgb=np.ascontiguousarray(rgb).copy();hdr=np.ascontiguousarray(hdr).copy()
    h=sha256(hdr.tobytes()).hexdigest();c=sha256(rgb.tobytes()).hexdigest()
    full=sha256(hdr.tobytes()+rgb.tobytes()).hexdigest()
    if (decode_visual_witness(hdr)!=ready.witness_hex or c!=frame.rgb_sha256 or
            h!=frame.witness_sha256 or full!=frame.full_rgb_sha256):
        raise ValueError('Actual WGC pixels/hash/witness mismatch')
    return WgcProof(run_id,frame.session_id,helper_hash,owner,ready.generation,ready.scene_digest,
                    ready.published_at,ready.deadline,f,b,e,t,h,full),rgb,hdr


class WgcWriterSession:
    """Single worker-side arming, capture and persistence; never accessed by Tk."""
    def __init__(self,provider: Any,output: Path,run_id: str,helper_hash: str,
                 require_live: Callable[[],None],stopped: threading.Event,
                 status: Callable[[str,int,str|dict],None],now: Callable[[],float]=time.perf_counter,*,pulse_attestor:Callable[[ReadyScene,WgcProof,np.ndarray],dict]|None=None,shard_assignment:ShardAssignment|None=None,shard_specs:tuple[SceneSpec,...]|None=None):
        self.provider,self.output,self.run_id,self.helper_hash=provider,output,run_id,helper_hash
        self.require_live,self.stopped,self.status,self.now=require_live,stopped,status,now
        self.armed=False;self.closed=False;self.poisoned=False;self.last_generation=0;self.last_qpc=-1
        self.terminal_guard_reason:GuardReason|None=None
        self.session_id=None;self.owner=None;self.pulse_attestor=pulse_attestor
        self.shard_assignment,self.shard_specs=shard_assignment,shard_specs
        context(run_id,helper_hash,shard_assignment)
        if shard_assignment is not None:
            from .passive_scene_wgc_shard import check_assignment
            if shard_specs is None or pulse_attestor is None:raise ValueError('Acquisition writer requires frozen specs and P2 pulse attestation')
            check_assignment(shard_assignment,run_id,helper_hash,shard_specs)
        elif shard_specs is not None:raise ValueError('Unassigned acquisition writer specs')

    def arm(self):
        if self.armed or self.closed or self.stopped.is_set():raise RuntimeError('Invalid WGC writer arming')
        self.status('provider_arm_start',0,'');self.require_live();self.provider.arm();self.require_live()
        if self.stopped.is_set():raise RuntimeError('Stopped during WGC provider arm')
        self.armed=True;self.status('provider_armed',0,'')

    def check(self,ready: ReadyScene):
        if self.stopped.is_set() or self.now()>=ready.deadline:raise TimeoutError('WGC READY expired/stopped')
        self.require_live()
        if self.stopped.is_set() or self.now()>=ready.deadline:raise TimeoutError('WGC READY expired after live check')

    def persist(self,ready: ReadyScene) -> WgcCaptureAck:
        if self.poisoned:raise ValueError('Failed WGC session may not be retried')
        try:return self._persist(ready)
        except BaseException:
            self.poisoned=True
            raise

    def _persist(self,ready: ReadyScene) -> WgcCaptureAck:
        if not self.armed or self.closed or ready.generation!=self.last_generation+1 or ready.generation>MAX_NATIVE_FRAMES:
            raise ValueError('WGC writer requires strict next READY generation')
        if self.shard_specs is not None and (ready.generation>len(self.shard_specs) or ready.spec!=self.shard_specs[ready.generation-1]):
            raise ValueError('Acquisition READY differs from preregistered scene/fold')
        if scene_digest(ready.spec,ready.oracle)!=ready.scene_digest or witness_hex(ready.generation,ready.scene_digest)!=ready.witness_hex:
            raise ValueError('Malformed WGC READY')
        self.check(ready)
        if self.now()<ready.published_at:raise ValueError('WGC capture before READY')
        self.status('provider_capture_start',ready.generation,'')
        frame=self.provider.capture_ready(ready)
        self.status('provider_frame_received',ready.generation,'')
        self.check(ready);proof,rgb,hdr=_proof(ready,frame,self.run_id,self.helper_hash,self.now())
        if (proof.qpc_frame_100ns<=self.last_qpc or (self.session_id is not None and proof.session_id!=self.session_id)
                or (self.owner is not None and proof.owner!=self.owner)):
            raise ValueError('WGC replayed/out-of-order frame or changed owner/session')
        pulse_observation=None if self.pulse_attestor is None else self.pulse_attestor(ready,proof,hdr)
        if self.shard_assignment is not None and not isinstance(pulse_observation,dict):raise ValueError('Acquisition missing actual P2 header attestation')
        self.session_id,self.owner=proof.session_id,proof.owner
        start,end=proof.qpc_capture_start_100ns/QPC_TICKS_PER_SECOND,proof.qpc_capture_end_100ns/QPC_TICKS_PER_SECOND
        rgb_hash=sha256(rgb.tobytes()).hexdigest();path=self.output/frame_ref(ready.generation);tmp=path.with_suffix('.candidate.tmp')
        meta={**context(self.run_id,self.helper_hash,self.shard_assignment),"generation":ready.generation,"spec":asdict(ready.spec),"oracle":asdict(ready.oracle),
              "scene_digest":ready.scene_digest,"witness_hex":ready.witness_hex,"rgb_sha256":rgb_hash,
              "capture_start":start,"capture_end":end,"ready_at":ready.published_at,"deadline":ready.deadline,"wgc":asdict(proof)}
        if pulse_observation is not None:meta['header_pulse_observation']=pulse_observation
        self.check(ready);self.status('candidate_write_start',ready.generation,'')
        with tmp.open('xb') as f:
            np.savez_compressed(f,rgb=rgb,witness_rgb=hdr,meta=np.asarray(canonical_json(meta).decode('utf-8')),**oracle_arrays(ready.oracle));f.flush();os.fsync(f.fileno())
        self.check(ready)
        if path.exists():raise FileExistsError('Duplicate WGC candidate generation')
        os.replace(tmp,path);file_hash=sha256(path.read_bytes()).hexdigest()
        self.check(ready);persisted=self.now()
        if not proof.received_at<=persisted<ready.deadline:raise TimeoutError('WGC persistence boundary invalid')
        self.last_qpc,self.last_generation=proof.qpc_frame_100ns,ready.generation
        self.status('candidate_persisted',ready.generation,'')
        return WgcCaptureAck(ready.generation,ready.scene_digest,ready.witness_hex,frame_ref(ready.generation),rgb_hash,file_hash,
                             start,end,persisted,ready.generation,ready.generation,proof,self.shard_assignment)

    def close(self):
        if self.closed:return
        self.closed=True;self.status('provider_close_start',self.last_generation,'')
        try:self.provider.close()
        finally:self.status('provider_closed',self.last_generation,'')


def writer_worker(session: WgcWriterSession,ready_queue: queue.Queue,ack_queue: queue.Queue,
                  armed: threading.Event,failed: threading.Event) -> None:
    try:
        session.arm();armed.set()
        while not session.stopped.is_set():
            try:ready=ready_queue.get(timeout=.05)
            except queue.Empty:continue
            if not isinstance(ready,ReadyScene):raise ValueError('Unexpected WGC READY payload')
            try:ack=session.persist(ready)
            except Exception as exc:
                if isinstance(exc,WgcQpcRejection):session.status('provider_qpc_rejection',ready.generation,exc.diagnostic_record())
                elif isinstance(exc,WgcHelperFutureTimeout):session.status('provider_helper_future_rejection',ready.generation,exc.diagnostic_record())
                session.status('provider_failure',ready.generation,failure_detail(exc))
                ack=CaptureFailure(ready.generation,failure_summary(exc))
            if session.stopped.is_set():return
            try:ack_queue.put_nowait(ack)
            except queue.Full:raise RuntimeError('WGC ACK queue overflow')
            session.status('ack_queued',ready.generation,'failure' if isinstance(ack,CaptureFailure) else 'candidate')
            if isinstance(ack,CaptureFailure):return
    except Exception as exc:
        session.terminal_guard_reason=guard_reason(exc)
        session.status('writer_failure',session.last_generation,failure_detail(exc));failed.set()
    finally:
        try:session.close()
        except Exception as exc:
            session.status('provider_close_failure',session.last_generation,failure_detail(exc));failed.set()


def accepted_record(item: AcceptedScene) -> dict:
    r,a=item.ready,item.ack
    if (not isinstance(a,WgcCaptureAck) or (r.generation,r.scene_digest,r.witness_hex)!=(a.generation,a.scene_digest,a.witness_hex)
            or (r.generation,r.scene_digest)!=(a.wgc.ready_generation,a.wgc.ready_digest)
            or a.frame_ref!=frame_ref(r.generation) or a.before_generation!=r.generation or a.after_generation!=r.generation
            or not is_hash(a.rgb_sha256) or not is_hash(a.file_sha256)
            or (r.published_at,r.deadline)!=(a.wgc.ready_published_at,a.wgc.ready_deadline)
            or scene_digest(r.spec,r.oracle)!=r.scene_digest or witness_hex(r.generation,r.scene_digest)!=r.witness_hex
            or not is_hash(a.wgc.witness_sha256) or not is_hash(a.wgc.full_rgb_sha256)
            or (a.capture_start,a.capture_end)!=(a.wgc.qpc_capture_start_100ns/QPC_TICKS_PER_SECOND,a.wgc.qpc_capture_end_100ns/QPC_TICKS_PER_SECOND)
            or not math.ceil(r.published_at*QPC_TICKS_PER_SECOND)<=a.wgc.qpc_frame_100ns<=a.wgc.qpc_capture_end_100ns):
        raise ValueError('Cannot journal non-WGC/mismatched accepted receipt')
    if not (r.published_at<=a.capture_start<a.capture_end<=a.wgc.received_at<=a.persisted_at<=item.accepted_at<r.deadline):
        raise ValueError('Invalid accepted WGC chronology')
    record={"generation":r.generation,"spec":asdict(r.spec),"oracle":asdict(r.oracle),"scene_digest":r.scene_digest,
            "witness_hex":a.witness_hex,"frame_ref":a.frame_ref,"rgb_sha256":a.rgb_sha256,"file_sha256":a.file_sha256,
            "capture_start":a.capture_start,"capture_end":a.capture_end,"persisted_at":a.persisted_at,
            "before_generation":a.before_generation,"after_generation":a.after_generation,"ready_at":r.published_at,
            "deadline":r.deadline,"accepted_at":item.accepted_at,"wgc":asdict(a.wgc)}
    if a.shard_assignment is not None:
        from .passive_scene_wgc_shard import check_assignment
        check_assignment(a.shard_assignment,a.wgc.run_id,a.wgc.helper_sha256)
        if r.spec.split!=a.shard_assignment.whole_run_fold:raise ValueError('Accepted acquisition ACK crossed fold')
        record['shard_assignment']=a.shard_assignment.json();record['training_admissible']=False
    return record


class AckJournal:
    """Background durable journal of GUI-accepted receipts only.

    The caller supplies immutable snapshots of controller.accepted. A candidate
    ACK or a file on disk is never sufficient. The final manifest + independent
    audit remains authority; no partial run promotion.
    """
    def __init__(self,output: Path,run_id: str,helper_hash: str,shard_assignment:ShardAssignment|None=None,shard_specs:tuple[SceneSpec,...]|None=None):
        self.output,self.ctx=output,context(run_id,helper_hash,shard_assignment);self._lock=threading.Lock();self._rows=[]
        self.shard_assignment,self.shard_specs=shard_assignment,shard_specs
        if shard_assignment is not None:
            from .passive_scene_wgc_shard import check_assignment
            if shard_specs is None:raise ValueError('Acquisition journal requires frozen specs')
            check_assignment(shard_assignment,run_id,helper_hash,shard_specs)
        elif shard_specs is not None:raise ValueError('Unassigned acquisition journal specs')

    def flush(self,accepted: tuple[AcceptedScene,...]) -> None:
        with self._lock:
            # An older immutable snapshot is safe but must still match every
            # previously persisted element it contains.
            for i,item in enumerate(accepted):
                record=accepted_record(item)
                if record['generation']!=i+1 or record['wgc']['run_id']!=self.ctx['run_id'] or record['wgc']['helper_sha256']!=self.ctx['helper_sha256']:
                    raise ValueError('Nonconsecutive/foreign WGC journal record')
                if record.get('shard_assignment')!=self.ctx.get('shard_assignment') or (
                    self.shard_specs is not None and (i>=len(self.shard_specs) or item.ready.spec!=self.shard_specs[i])):
                    raise ValueError('Cannot mix/relabel acquired and diagnostic ACK records')
                if i<len(self._rows):
                    expected={k:v for k,v in self._rows[i].items() if k not in ('ack_journal_ref','ack_journal_sha256')}
                    if expected!=record:raise ValueError('Accepted WGC record mutated')
                    continue
                ref=f'ack_journal/generation-{i+1:05d}.json';path=self.output/ref
                _json_new(path,{**self.ctx,"accepted":record})
                self._rows.append({**record,"ack_journal_ref":ref,"ack_journal_sha256":sha256(path.read_bytes()).hexdigest()})

    def rows(self) -> list[dict]:
        with self._lock:return [dict(x) for x in self._rows]


def write_result(output: Path,run_id: str,helper_hash: str,specs: tuple[SceneSpec,...],result: CollectionResult,
                 journal: AckJournal,worker_still_live: bool=False,diagnostic_failed: bool=False,diagnostic:dict|None=None,stage_context:dict|None=None,pulse_context:dict|None=None,pulse_count:int=0,shard_assignment:ShardAssignment|None=None) -> dict:
    _validate_diagnostic(specs,diagnostic);_validate_stage_context(helper_hash,stage_context)
    _validate_acquisition(run_id,helper_hash,specs,diagnostic,stage_context,pulse_context,shard_assignment)
    if journal.ctx!=context(run_id,helper_hash,shard_assignment) or journal.shard_assignment!=shard_assignment or (
        shard_assignment is not None and journal.shard_specs!=specs):raise ValueError('Final acquisition journal identity mismatch')
    stage_summary=None
    if stage_context is not None:
        try:
            stage_manifest=output/'stage_trace_manifest.json';stage_trace=output/'native_stage_trace.jsonl'
            sr=json.loads(stage_manifest.read_text(encoding='utf-8'));trace_bytes=stage_trace.read_bytes()
            sessions={item.ack.wgc.session_id for item in result.accepted if isinstance(item.ack,WgcCaptureAck)}
            if (sr.get('run_id')!=run_id or sr.get('helper_sha256')!=helper_hash or sr.get('source_plan_sha256')!=stage_context['source_plan_sha256']
                    or sr.get('trace_variant')!='wgc_stage_p0_v1' or sr.get('trace_file')!='native_stage_trace.jsonl'
                    or sr.get('trace_sha256')!=sha256(trace_bytes).hexdigest() or sr.get('record_count')!=sr.get('durable_count')
                    or sr.get('record_count')!=len(trace_bytes.splitlines()) or (sessions and sessions!={sr.get('session_id')})
                    or not sr.get('drained') or sr.get('overflow') or sr.get('error') or (result.complete and not sr.get('complete'))):
                raise ValueError('P0 stage trace absent/incomplete integrity')
            if shard_assignment is not None and result.complete:
                terminal=sr.get('terminal_generations')
                if (sr.get('generation_count')!=len(specs) or not isinstance(terminal,list) or
                    len(terminal)!=len(specs) or any(not isinstance(t,dict) or set(t)!= {'generation','stage','sequence'} or
                    t['generation']!=i or t['stage']!='emit_frame' or type(t['sequence']) is not int for i,t in enumerate(terminal,1)) or
                    not 0<terminal[0]['sequence'] or terminal[-1]['sequence']!=sr['record_count'] or
                    any(b['sequence']<=a['sequence'] for a,b in zip(terminal,terminal[1:]))):
                    raise ValueError('Acquisition complete stage manifest lacks exact terminal emit sequence')
            stage_summary={"manifest_sha256":sha256(stage_manifest.read_bytes()).hexdigest(),"record_count":sr['record_count'],"complete":sr['complete']}
        except Exception:
            diagnostic_failed=True;stage_summary={"manifest_sha256":None,"record_count":None,"complete":False}
    pulse_summary=None
    if pulse_context is not None:
        try:
            from .passive_scene_wgc_pulse import validate_context,trace_summary
            validate_context(stage_context,pulse_context)
            pulse_summary=trace_summary(output,run_id,pulse_context,pulse_count,result,specs)
        except Exception:
            diagnostic_failed=True;pulse_summary={'sha256':None,'record_count':None,'durable_count':None}
    reason=result.reason;error=''
    try:journal.flush(result.accepted)
    except Exception as exc:error=f'Accepted journal failure: {type(exc).__name__}: {exc}'
    rows=journal.rows()
    valid=not (worker_still_live or diagnostic_failed or error) and len(rows)==len(result.accepted)==len(specs)
    complete=bool(result.complete and valid)
    if not complete:reason='; '.join(x for x in (reason,error,'WGC worker still live' if worker_still_live else '',
                    'WGC diagnostics failed' if diagnostic_failed else '', 'Incomplete durable accepted record set' if len(rows)!=len(specs) else '') if x)
    data={**context(run_id,helper_hash,shard_assignment),"planned_count":len(specs),"complete":complete,"training_admissible":False,"training_admissibility":"Requires separate independent audit and sufficient qualified coverage",
          "abort_reason":reason,"accepted_frames":rows,"accepted_count":len(rows),"ack_journal_count":len(rows),
          "train_frames":sum(r['spec']['split']=='train' for r in rows),"val_frames":sum(r['spec']['split']=='val' for r in rows),
          "worker_still_live_at_shutdown":bool(worker_still_live),"diagnostic_failed":bool(diagnostic_failed),
          "events":[asdict(e) for e in result.events],"unacknowledged_artifact_policy":"Only final verified complete manifest; journal alone is diagnostic"}
    if diagnostic is not None:data['diagnostic']=diagnostic
    if stage_context is not None:data.update(stage_instrumentation=stage_context,stage_trace=stage_summary)
    if pulse_context is not None:data.update(header_pulse_instrumentation=pulse_context,header_pulse_trace=pulse_summary)
    _json_new(output/'manifest.json',data);return data
