"""Optional, separately armed WGC passive collector adapter.

The existing PrintWindow collector remains unchanged/default. This module may
be imported/tested without a window, capture item, D3D device or GPU work. A
future explicitly authorized CLI invocation uses its own bounded exact child
supervisor and hash-pinned WGC helper. No capture has yet been validated here.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import sysconfig
import threading
import time
import uuid
from typing import Any,TYPE_CHECKING
if TYPE_CHECKING:
    from .passive_scene_wgc_shard import AcquisitionContract

from . import ARENA_H,ARENA_W,ARENA_X,ARENA_Y,OUT,ROOT
from .guard_diagnostics import GuardReason, arming_abort_reason, failure_summary, watchdog_input_reason
from .passive_scene_runner import FULL_H,WITNESS_H,CollectionResult,PassiveController,SceneSpec,is_hash
from .passive_scene_wgc_manifest import select_wgc_capture_plan
from .passive_scene_tk import TkSceneRenderer,wait_owned_child
from .passive_scene_wgc import AckJournal,WgcWriterSession,prepare_output,write_result,writer_worker
from .wgc_owned_provider import HELPNAME,MAX_NATIVE_FRAMES,OwnedWgcProvider
from .wgc_owned_stage_provider import StageOwnedWgcProvider
from .passive_scene_wgc_pulse import (FutureDiscardInbox,PulsePump,PulseTkSceneRenderer,attest_pulse,pulse_plan_context,validate_context,encode_request_line,TRACE_FILE)

JOURNAL_DEADLINE_SECONDS=1.5
ARM_DEADLINE_SECONDS=5.


def journal_gate(phase: str,accepted: tuple,durable_count: int,now: float) -> str:
    """Pure decision only: never take journal's disk/lock on a Tk callback."""
    if phase not in ('next','finalize') or durable_count==len(accepted):return 'advance'
    if durable_count<0 or durable_count>len(accepted) or not accepted:return 'invalid'
    return 'timeout' if now-accepted[-1].accepted_at>=JOURNAL_DEADLINE_SECONDS else 'wait'


def status_event(stage:str,generation:int,detail:str|dict,at:float)->dict:
    """Structured timing evidence is never truncated into a generic error string."""
    event={'stage':stage,'generation':generation,'at':at}
    if stage=='provider_qpc_rejection':
        fields={'schema_version','reason_codes','ready_qpc_100ns','frame_qpc_100ns','capture_begin_qpc_100ns',
                'capture_end_qpc_100ns','parent_receive_qpc_100ns','receive_tolerance_100ns','previous_frame_qpc_100ns'}
        allowed={'frame_before_ready','frame_after_capture_end','capture_begin_before_ready','capture_end_before_begin',
                 'capture_end_after_receive_tolerance','frame_nonmonotonic'}
        if (not isinstance(detail,dict) or set(detail)!=fields or type(detail['schema_version']) is not int or detail['schema_version']!=1
                or not isinstance(detail['reason_codes'],list) or not detail['reason_codes'] or
                any(not isinstance(x,str) or x not in allowed for x in detail['reason_codes']) or
                len(set(detail['reason_codes']))!=len(detail['reason_codes']) or
                any(type(detail[k]) is not int for k in fields-{'schema_version','reason_codes','previous_frame_qpc_100ns'}) or
                detail['receive_tolerance_100ns']!=100000 or
                (detail['previous_frame_qpc_100ns'] is not None and type(detail['previous_frame_qpc_100ns']) is not int)):
            raise ValueError('Malformed structured WGC QPC rejection diagnostic')
        event.update(detail='strict QPC rejection; numeric fields retained',qpc_rejection={**detail,'reason_codes':list(detail['reason_codes'])})
    elif stage=='provider_helper_future_rejection':
        fields={'schema_version','reason_code','ready_qpc_100ns','last_frame_qpc_100ns','capture_begin_qpc_100ns',
                'capture_end_qpc_100ns','discarded_count','parent_receive_qpc_100ns','received_after_ready_deadline'}
        if (not isinstance(detail,dict) or set(detail)!=fields or type(detail['schema_version']) is not int or detail['schema_version']!=1
                or detail['reason_code']!='helper_future_frame_discard_timeout' or
                any(type(detail[k]) is not int for k in fields-{'schema_version','reason_code','received_after_ready_deadline'}) or
                type(detail['received_after_ready_deadline']) is not bool or
                not detail['ready_qpc_100ns']<=detail['capture_begin_qpc_100ns']<=detail['capture_end_qpc_100ns']<detail['last_frame_qpc_100ns'] or
                not 1<=detail['discarded_count']<=100000):raise ValueError('Malformed strict helper future rejection diagnostic')
        event.update(detail='strict helper rejected future frame(s); numeric fields retained',helper_future_rejection=dict(detail))
    elif stage in ('provider_failure','writer_failure','provider_close_failure') and isinstance(detail,dict):
        if (set(detail)!={'schema_version','reason_code'} or type(detail['schema_version']) is not int
                or detail['schema_version']!=1 or type(detail['reason_code']) is not str
                or detail['reason_code'] not in {reason.value for reason in GuardReason}):
            raise ValueError('Malformed closed-vocabulary guard refusal diagnostic')
        event.update(detail='SafetyViolationError: '+detail['reason_code'],guard_refusal=dict(detail))
    else:
        if not isinstance(detail,str):raise ValueError('Unexpected structured status payload')
        event['detail']=detail[:300]
    return event


def validate_wgc_duration(max_seconds:float,diagnostic:bool)->None:
    if type(max_seconds) not in (float,int) or not 5<=max_seconds<=(14 if diagnostic else 30):
        raise ValueError('WGC diagnostic is bounded to 5–14s; other prototype runs to 5–30s')


def verified_helper(path: Path,expected_sha256: str) -> Path:
    resolved=path.resolve(strict=True)
    if (resolved.name.casefold()!=HELPNAME.casefold() or not resolved.is_file() or not is_hash(expected_sha256)
            or sha256(resolved.read_bytes()).hexdigest()!=expected_sha256):
        raise ValueError('Unreviewed WGC helper identity')
    return resolved


def stage_plan_context(specs:tuple[SceneSpec,...],helper_sha256:str,plan_path:Path|None,plan_sha256:str|None,stage_p0:bool)->dict|None:
    if not stage_p0:
        if plan_path is not None or plan_sha256 is not None:raise ValueError('P0 source plan requires explicit stage mode')
        return None
    if plan_path is None or not is_hash(plan_sha256):raise ValueError('Explicit hash-pinned P0 research plan required')
    path=plan_path.resolve(strict=True)
    if not path.is_relative_to((ROOT/'research').resolve()) or not path.is_file() or sha256(path.read_bytes()).hexdigest()!=plan_sha256:
        raise ValueError('P0 research plan identity mismatch')
    plan=json.loads(path.read_text(encoding='utf-8'));declared=plan.get('selected_specs',plan.get('scenes'))
    if (declared!=json.loads(json.dumps([asdict(s) for s in specs])) or plan.get('stage_helper_sha256')!=helper_sha256
            or plan.get('training_admissible') is not False):raise ValueError('P0 plan scene/helper/diagnostic binding mismatch')
    return {"variant":"wgc_stage_p0_v1","source_plan_sha256":plan_sha256,"helper_sha256":helper_sha256,
            "trace_file":"native_stage_trace.jsonl","trace_manifest":"stage_trace_manifest.json","diagnostic_only":True,"training_admissible":False}


def run_wgc_native(output: Path,specs: tuple[SceneSpec,...],helper_path: Path,helper_sha256: str,*,
                   max_seconds: float,hard_exit_on_stall: bool=False,diagnostic:dict|None=None,stage_context:dict|None=None,pulse_context:dict|None=None,shard_contract:AcquisitionContract|None=None,expected_input_tick:int|None=None) -> dict:
    """Only the separately reviewed, dedicated CLI is permitted to call this live."""
    validate_wgc_duration(max_seconds,diagnostic is not None or stage_context is not None)
    validate_context(stage_context,pulse_context)
    acquisition=shard_contract is not None;assignment=None
    if acquisition:
        from .passive_scene_wgc_shard import check_contract,check_reserved_log
        check_contract(shard_contract,output,specs,helper_sha256,stage_context,pulse_context,max_seconds)
        if diagnostic is not None or type(expected_input_tick) is not int or not hard_exit_on_stall:raise ValueError('Acquisition requires bounded dedicated worker, fixed parent input sentinel and no diagnostic replay')
        check_reserved_log(shard_contract)
        assignment=shard_contract.assignment
    elif expected_input_tick is not None:raise ValueError('Unexpected acquisition parent input sentinel')
    if (os.name!='nt' or not 1<=len(specs)<=MAX_NATIVE_FRAMES
            or (not acquisition and output.resolve().parent!=OUT.resolve()) or output.exists()):
        raise ValueError('WGC run requires fresh scoped output and bounded Windows frame/time limit')
    helper=verified_helper(helper_path,helper_sha256)
    from .native_guard import (OwnedDesktopGuard,SafetyViolationError,external_held_input,root_of,
                               session_input_idle_ms,session_last_input_tick,window_identity,window_rect)
    from .win32_driver import enable_dpi_awareness
    tick=session_last_input_tick()
    if session_input_idle_ms()<(60000 if acquisition else 5000) or external_held_input() or session_last_input_tick()!=tick or (acquisition and tick!=expected_input_tick):
        raise SafetyViolationError('Passive WGC requires untouched input and idle preflight',reason=GuardReason.INPUT_PREFLIGHT_FAILED)
    run_id=uuid.uuid4().hex if assignment is None else assignment.run_id
    stop,armed,worker_failed,diagnostic_failed,abort_requested,logger_done,watchdog_done=[threading.Event() for _ in range(7)]
    ready_q: queue.Queue=queue.Queue(maxsize=1);ack_q: queue.Queue=queue.Queue(maxsize=1)
    status_q: queue.Queue=queue.Queue(maxsize=512)
    controller: PassiveController|None=None;session: WgcWriterSession|None=None
    pulse_inbox=FutureDiscardInbox() if pulse_context is not None else None;pulse_pump:PulsePump|None=None
    root=worker=journal=None;result:CollectionResult|None=None
    heartbeat=[time.perf_counter()];started=heartbeat[0];durable_count=[0];watchdog_reason=[''];worker_stage=['none',0]
    def status(stage: str,g: int,detail: str|dict=''):
        # No filesystem or blocking wait; callable from GUI, worker or watchdog.
        worker_stage[:]=[stage,g]
        try:status_q.put_nowait(status_event(stage,g,detail,time.perf_counter()))
        except queue.Full:diagnostic_failed.set()
    def input_changed():return session_last_input_tick()!=tick or external_held_input()
    def passive_failure()->GuardReason|None:
        # Preserve the original predicate order and short circuit, including
        # asking the OS about input only after the other live gates pass.
        if stop.is_set():return GuardReason.SESSION_STOPPED
        if abort_requested.is_set():return GuardReason.SESSION_ABORT_REQUESTED
        if worker_failed.is_set():return GuardReason.WORKER_FAILURE
        if diagnostic_failed.is_set():return GuardReason.DIAGNOSTIC_FAILURE
        if not time.perf_counter()-started<max_seconds:return GuardReason.DEADLINE
        if input_changed():return GuardReason.INPUT_CHANGED
        return None
    def passive_live():return passive_failure() is None
    def mark():heartbeat[0]=time.perf_counter()
    def watchdog():
        while not watchdog_done.wait(.1):
            now=time.perf_counter()
            input_fault=watchdog_input_reason(stop.is_set,input_changed)
            reason=(input_fault.value if input_fault is not None else 'overall WGC deadline' if now-started>=max_seconds else
                    'GUI heartbeat expired' if now-heartbeat[0]>=8 else '')
            if reason:
                watchdog_reason[0]=reason;abort_requested.set()
                current=controller;stage,g=worker_stage.copy()
                status('watchdog_abort_requested',current.generation if current else 0,
                       f'{reason}; heartbeat_age_ms={(now-heartbeat[0])*1000:.1f}; phase={current.phase if current else "startup"}; prior_writer_stage={stage}/{g}')
                active=session
                if active is not None:
                    # Provider owns only its exact helper; close is idempotent.
                    # Never block watchdog on helper teardown.
                    def close_helper():
                        try:active.provider.close()
                        except Exception as e:status('watchdog_helper_close_error',0,str(e))
                    threading.Thread(target=close_helper,daemon=True,name='wgc-watchdog-helper-close').start()
                if watchdog_done.wait(2):return
                if hard_exit_on_stall:os._exit(70)  # dedicated owning child only; supervisor also bounded
                return
    def sideband():
        gui_index=0;pulse_index=0
        try:
            with (output/'gui_trace.jsonl').open('x',encoding='utf-8') as gf,(output/'provider_trace.jsonl').open('x',encoding='utf-8') as sf, ((output/TRACE_FILE).open('x',encoding='utf-8',newline='\n') if pulse_context is not None else nullcontext(None)) as pf:
                while True:
                    current=controller
                    if current is not None:
                        events=tuple(current.events[gui_index:])
                        for e in events:gf.write(json.dumps(asdict(e),ensure_ascii=False)+'\n')
                        if events:gf.flush();gui_index+=len(events)
                        snapshot=tuple(current.accepted)
                        if len(snapshot)>durable_count[0]:
                            journal.flush(snapshot)
                            durable_count[0]=len(journal.rows())
                            status('accepted_journal_durable',durable_count[0],'')
                    while True:
                        try:e=status_q.get_nowait()
                        except queue.Empty:break
                        sf.write(json.dumps(e,ensure_ascii=False)+'\n')
                    sf.flush()
                    if pf is not None and pulse_pump is not None:
                        batch=tuple(pulse_pump.records[pulse_index:])
                        for request in batch:pf.write(encode_request_line(request))
                        if batch:pf.flush();os.fsync(pf.fileno());pulse_index+=len(batch)
                    if logger_done.is_set():
                        if pf is not None:pf.flush();os.fsync(pf.fileno())
                        return
                    logger_done.wait(.02)
        except Exception as exc:
            diagnostic_failed.set()
            # A diagnostic failure is never converted to a complete run.
            watchdog_reason[0]=f'diagnostic sideband failure: {type(exc).__name__}: {exc}'[:240]
    wt=threading.Thread(target=watchdog,daemon=True,name='wgc-passive-watchdog');lt=threading.Thread(target=sideband,daemon=True,name='wgc-passive-sideband')
    wt.start();logger_started=False
    try:
        if acquisition:check_reserved_log(shard_contract)
        prepare_output(output,run_id,helper_sha256,specs,diagnostic,stage_context,pulse_context,assignment);journal=AckJournal(output,run_id,helper_sha256,assignment,specs if acquisition else None);mark()
        lt.start();logger_started=True
        enable_dpi_awareness()
        import tkinter as tk
        import tkinter.font as tkfont
        reason=passive_failure()
        if reason is not None:raise SafetyViolationError('Session stopped before WGC owned window creation',reason=reason)
        root=tk.Tk();root.withdraw();root.title('OpenSkydive owned WGC passive test window');root.overrideredirect(True)
        root.geometry(f'{ARENA_W}x{FULL_H}+{ARENA_X}+{ARENA_Y-WITNESS_H}');root.resizable(False,False)
        renderer=(PulseTkSceneRenderer if pulse_context is not None else TkSceneRenderer)(root,tk,tkfont)
        def finish(value: CollectionResult):
            nonlocal result
            if not value.complete and watchdog_reason[0]:value=CollectionResult(False,value.reason+'; '+watchdog_reason[0],value.accepted,value.events)
            result=value;stop.set()
            if pulse_pump is not None:pulse_pump.clear()
            mark();root.quit()
        def abort(reason: str):
            if controller is not None:controller.abort(reason)
            elif result is None:finish(CollectionResult(False,reason,(),()))
        def schedule(delay: int,callback):
            def turn():
                mark()
                current=controller
                if current is not None and current.result is None:
                    decision=journal_gate(current.phase,tuple(current.accepted),durable_count[0],time.perf_counter())
                    if decision!='advance':
                        reason=passive_failure()
                        if reason is not None:current.abort('WGC journal wait stopped: '+reason.value);return
                        if decision in ('timeout','invalid'):current.abort('WGC accepted journal durability deadline/invalid count');return
                        root.after(10,turn);return
                callback()
                if pulse_pump is not None:
                    try:pulse_pump.pump()
                    except Exception as exc:abort('P2 header pulse failed: '+failure_summary(exc))
                mark()
            return root.after(delay,turn)
        def take_ack():
            try:return ack_q.get_nowait()
            except queue.Empty:return None
        def bootstrap():
            nonlocal controller,worker,session,pulse_pump
            mark()
            try:
                reason=passive_failure()
                if reason is not None:raise SafetyViolationError('Session stopped before WGC arming',reason=reason)
                hwnd=root_of(int(root.winfo_id()));identity=window_identity(hwnd)
                expected=(ARENA_X,ARENA_Y-WITNESS_H,ARENA_X+ARENA_W,ARENA_Y+ARENA_H)
                if identity is None or identity.pid!=os.getpid() or window_rect(hwnd)!=expected:raise SafetyViolationError('Exact owned WGC root/geometry mismatch')
                guard=OwnedDesktopGuard([hwnd],hwnd,os.getpid(),(expected[0],expected[1],ARENA_W,FULL_H),lambda:not stop.is_set(),targeted_only=True,input_tick=tick)
                def live_writer():
                    reason=passive_failure()
                    if reason is not None:raise SafetyViolationError('WGC passive session changed',reason=reason)
                    guard.require_live_session()
                if stage_context is None:
                    provider=OwnedWgcProvider(helper,guard,expected_helper_sha256=helper_sha256,run_id=run_id,allow_native_capture=True)
                else:
                    provider=StageOwnedWgcProvider(helper,guard,expected_helper_sha256=helper_sha256,run_id=run_id,allow_native_capture=True,
                                                  trace_output=output,source_plan_sha256=stage_context['source_plan_sha256'],future_discard_sink=None if pulse_inbox is None else pulse_inbox.notify)
                def verify_pulse(ready,proof,header):
                    if pulse_pump is None:raise RuntimeError('P2 pulse attestor not initialized')
                    return attest_pulse(ready,proof,header,tuple(pulse_pump.records))
                session=WgcWriterSession(provider,output,run_id,helper_sha256,live_writer,stop,status,pulse_attestor=None if pulse_inbox is None else verify_pulse,shard_assignment=assignment,shard_specs=specs if acquisition else None)
                worker=threading.Thread(target=writer_worker,args=(session,ready_q,ack_q,armed,worker_failed),daemon=True,name='wgc-passive-capture-worker')
                controller=PassiveController(specs,schedule,time.perf_counter,renderer,ready_q.put_nowait,take_ack,passive_live,finish,
                                             settle_ms=50,poll_ms=10,render_timeout_s=3,capture_timeout_s=3)
                if pulse_inbox is not None:
                    def current_ready():
                        return controller.ready if (controller.result is None and controller.phase=='waiting_ack' and ack_q.empty()) else None
                    def guard_pulse():
                        live_writer()
                        if guard.scene()!=((hwnd,expected),):raise SafetyViolationError('P2 owned visible geometry changed')
                        guard.require_children(hwnd)
                    pulse_pump=PulsePump(run_id,helper_sha256,pulse_inbox,time.perf_counter,current_ready,passive_live,guard_pulse,renderer.pulse)
                deadline=time.perf_counter()+ARM_DEADLINE_SECONDS
                worker.start()
                def wait_arm():
                    reason=passive_failure()
                    if reason is not None:abort(arming_abort_reason(reason,session.terminal_guard_reason));return
                    if armed.is_set():controller.start();return
                    if time.perf_counter()>=deadline:abort('WGC arming deadline');return
                    schedule(10,wait_arm)
                schedule(10,wait_arm)
            except Exception as exc:abort(failure_summary(exc))
        root.protocol('WM_DELETE_WINDOW',lambda:abort('Owned WGC window closed'))
        root.bind('<Escape>',lambda _e:abort('Operator stopped WGC passive window'))
        reason=passive_failure()
        if reason is not None:raise SafetyViolationError('Session stopped before showing WGC owned window',reason=reason)
        root.deiconify();schedule(120,bootstrap);root.mainloop()
        if result is None:result=CollectionResult(False,'Owned WGC GUI exited without terminal state',(),())
    except Exception as exc:
        if result is None:result=CollectionResult(False,failure_summary(exc),(),())
    finally:
        stop.set();mark()
        if root is not None:
            try:root.destroy()
            except Exception:pass
        if worker is not None:worker.join(timeout=.5)
        # If worker is still blocked, request cleanup of only its exact helper.
        if worker is not None and worker.is_alive() and session is not None:
            def close_late():
                try:session.provider.close()
                except Exception as exc:status('late_provider_close_error',0,str(exc))
            threading.Thread(target=close_late,daemon=True,name='wgc-late-helper-close').start()
        mark();logger_done.set()
        if logger_started:lt.join(timeout=.5)
        if logger_started and lt.is_alive():diagnostic_failed.set()
    try:
        if journal is None:raise RuntimeError('WGC output preparation failed; no final record')
        assert result is not None
        return write_result(output,run_id,helper_sha256,specs,result,journal,
                            bool(worker and worker.is_alive()),diagnostic_failed.is_set() or worker_failed.is_set(),diagnostic,stage_context,pulse_context,0 if pulse_pump is None else len(pulse_pump.records),assignment)
    finally:
        watchdog_done.set();wt.join(timeout=.3)


def run_supervised_wgc(output: Path,train_count: int,val_count: int,max_seconds: float,helper_path: Path,helper_sha256: str,*,balanced_pilot: bool=False,train_seed_base: int|None=None,val_seed_base: int|None=None,
                       qpc_diagnostic:bool=False,diagnostic_source_sha256:str|None=None,stage_p0:bool=False,stage_plan:Path|None=None,stage_plan_sha256:str|None=None,header_pulse_p2:bool=False):
    validate_wgc_duration(max_seconds,qpc_diagnostic or stage_p0)
    if os.name!='nt' or output.resolve().parent!=OUT.resolve() or output.exists():raise ValueError('Invalid bounded WGC supervisor output/time')
    specs,diagnostic=select_wgc_capture_plan(train_count,val_count,balanced_pilot=balanced_pilot,train_seed_base=train_seed_base,val_seed_base=val_seed_base,qpc_diagnostic=qpc_diagnostic,diagnostic_source_sha256=diagnostic_source_sha256)
    if len(specs)>MAX_NATIVE_FRAMES:raise ValueError('WGC prototype frame cap')
    stage_context=stage_plan_context(specs,helper_sha256,stage_plan,stage_plan_sha256,stage_p0)
    pulse_plan_context(stage_context,stage_plan,header_pulse_p2)
    helper=verified_helper(helper_path,helper_sha256);base=Path(sys._base_executable).resolve()
    if not base.is_file() or base.name.casefold()!='python.exe':raise RuntimeError('Direct base interpreter unavailable')
    token=uuid.uuid4().hex;env=dict(os.environ);env.update({'PYTHONPATH':os.pathsep.join((str(ROOT),sysconfig.get_path('purelib'))),
        'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENSKYDIVE_WGC_COLLECTOR_TOKEN':token})
    args=[str(base),'-m','openskydive.duplex.passive_scene_wgc_tk','--execute-wgc-native','--output',str(output.resolve()),
          '--train-count',str(train_count),'--val-count',str(val_count),'--max-seconds',str(max_seconds),'--helper',str(helper),
          '--helper-sha256',helper_sha256,'--worker-parent',str(os.getpid()),'--worker-token',token]
    if balanced_pilot:args.extend(['--balanced-pilot','--train-seed-base',str(train_seed_base),'--val-seed-base',str(val_seed_base)])
    if qpc_diagnostic:args.extend(['--qpc-diagnostic','--diagnostic-source-sha256',str(diagnostic_source_sha256)])
    if stage_p0:args.extend(['--stage-p0','--stage-plan',str(stage_plan.resolve()),'--stage-plan-sha256',str(stage_plan_sha256)])
    if header_pulse_p2:args.append('--header-pulse-p2')
    with output.with_name(output.name+'.supervisor.log').open('xb') as log:
        process=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        return wait_owned_child(process,max_seconds+3)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--helper',type=Path,required=True);p.add_argument('--helper-sha256',required=True)
    p.add_argument('--train-count',type=int,default=2);p.add_argument('--val-count',type=int,default=2);p.add_argument('--max-seconds',type=float,default=14)
    p.add_argument('--balanced-pilot',action='store_true');p.add_argument('--train-seed-base',type=int);p.add_argument('--val-seed-base',type=int)
    p.add_argument('--qpc-diagnostic',action='store_true');p.add_argument('--diagnostic-source-sha256')
    p.add_argument('--stage-p0',action='store_true');p.add_argument('--stage-plan',type=Path);p.add_argument('--stage-plan-sha256');p.add_argument('--header-pulse-p2',action='store_true')
    p.add_argument('--execute-wgc-native',action='store_true');p.add_argument('--worker-parent',type=int,help=argparse.SUPPRESS);p.add_argument('--worker-token',help=argparse.SUPPRESS);a=p.parse_args()
    if not a.execute_wgc_native:p.error('Explicit reviewed WGC native authorization required')
    if a.worker_parent is None and a.worker_token is None:
        rc,timed=run_supervised_wgc(a.output,a.train_count,a.val_count,a.max_seconds,a.helper,a.helper_sha256,balanced_pilot=a.balanced_pilot,train_seed_base=a.train_seed_base,val_seed_base=a.val_seed_base,qpc_diagnostic=a.qpc_diagnostic,diagnostic_source_sha256=a.diagnostic_source_sha256,stage_p0=a.stage_p0,stage_plan=a.stage_plan,stage_plan_sha256=a.stage_plan_sha256,header_pulse_p2=a.header_pulse_p2)
        print('WGC_PASSIVE_SUPERVISOR '+json.dumps({'exit_code':rc,'outer_timeout':timed,'manifest':(a.output/'manifest.json').is_file()}),flush=True);raise SystemExit(70 if timed else rc)
    if a.worker_parent!=os.getppid() or not a.worker_token or a.worker_token!=os.environ.pop('OPENSKYDIVE_WGC_COLLECTOR_TOKEN',None):p.error('WGC worker requires exact owning supervisor/token')
    specs,diagnostic=select_wgc_capture_plan(a.train_count,a.val_count,balanced_pilot=a.balanced_pilot,train_seed_base=a.train_seed_base,val_seed_base=a.val_seed_base,qpc_diagnostic=a.qpc_diagnostic,diagnostic_source_sha256=a.diagnostic_source_sha256)
    stage_context=stage_plan_context(specs,a.helper_sha256,a.stage_plan,a.stage_plan_sha256,a.stage_p0)
    pulse_context=pulse_plan_context(stage_context,a.stage_plan,a.header_pulse_p2)
    result=run_wgc_native(a.output,specs,a.helper,a.helper_sha256,max_seconds=a.max_seconds,hard_exit_on_stall=True,diagnostic=diagnostic,stage_context=stage_context,pulse_context=pulse_context)
    print('WGC_PASSIVE_RESULT '+json.dumps({k:result[k] for k in ('complete','accepted_count','train_frames','val_frames','abort_reason','worker_still_live_at_shutdown')}),flush=True);raise SystemExit(0 if result['complete'] else 2)

if __name__=='__main__':main()
