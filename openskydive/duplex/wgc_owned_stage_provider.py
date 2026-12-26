"""Optional WGC P0 stage-trace provider, CPU-testable; no live on import.

Native stderr is drained independently into a bounded validated lifecycle ledger.
RGB remains the original stdout protocol. Parent FRAME acceptance requires its
normal emit_frame END trace durably written inside the same READY deadline.
"""
from __future__ import annotations
import hashlib,json,math,os,subprocess,threading,time
from pathlib import Path
from typing import Any,Callable
from .passive_scene_runner import ReadyScene,is_hash
from .wgc_owned_provider import (DirectHelperTransport,OwnedWgcProvider,WgcBoundaryError,WindowsKillOnCloseJob,
                                 QPC_TICKS_PER_SECOND,MAX_NATIVE_FRAMES,_validate_helper)

TRACE_VARIANT='wgc_stage_p0_v1'; TRACE_VERSION=1; RESERVE_TICKS=500000
MAX_TRACE_RECORDS=1024;MAX_GENERATION_RECORDS=128;MAX_STAGE_LINE=256
STAGES=('command','item','device','pool_session','start_capture','frame_wait','surface','staging','copy_map','rgb_copy','frame_close','session_close','emit_frame','future_discard','failure')


def absolute_budget(ready:int,deadline:int,now:int,reserve:int=RESERVE_TICKS)->tuple[int,int]:
    if (any(type(x) is not int for x in (ready,deadline,now,reserve)) or reserve!=RESERVE_TICKS or deadline<=ready or
            deadline-ready>3*QPC_TICKS_PER_SECOND or deadline<=reserve or now<ready):return 0,0
    work=deadline-reserve
    return (work,max(0,(work-now)//10000)) if work>ready and now<work else (work,0)


def _pairs(names):return [(name,phase) for name in names for phase in ('B','E')]
_INITIAL=[('command','E')]+_pairs(('item','device','pool_session','start_capture','frame_wait','surface','staging','copy_map','rgb_copy','frame_close'))+[('branch','')]
_REPEAT=_pairs(('frame_wait','surface','copy_map','rgb_copy','frame_close'))+[('branch','')]
_TAIL=[('session_close','E')]+_pairs(('emit_frame',))


class StageTraceLedger:
    """One bounded run/session, independent reader and durable file writer.

    No native calls; source plan hash and helper binary pin are external inputs.
    The GUI never takes this lock or writes the trace. A missing terminal native
    stage is explicitly incomplete, even if the process/Job closes normally.
    """
    def __init__(self,output:Path,run_id:str,helper_sha256:str,source_plan_sha256:str,*,future_discard_sink:Callable[[dict],None]|None=None):
        if not isinstance(run_id,str) or not run_id or not is_hash(helper_sha256) or not is_hash(source_plan_sha256):raise ValueError('Invalid P0 trace identity')
        self.output,self.run_id,self.helper_sha256,self.source_plan_sha256=output,run_id,helper_sha256,source_plan_sha256
        self._future_discard_sink=future_discard_sink
        self.session_id=None;self._condition=threading.Condition();self._finish_lock=threading.Lock();self._rows=[];self._durable=0;self._expected={};self._step=[];self._terminal={};self._current=0;self._gen_count=0;self._last_qpc=-1
        self._error='';self._overflow=False;self._done=False;self._drained=False;self._writer=None;self._manifest=None

    def bind_session(self,session_id:str):
        with self._condition:
            if self.session_id is not None or len(session_id)!=32 or any(c not in '0123456789abcdef' for c in session_id):raise WgcBoundaryError('Invalid/duplicate P0 trace session')
            self.session_id=session_id
            file=(self.output/'native_stage_trace.jsonl').open('xb')
            def writer():
                try:
                    with file:
                        while True:
                            with self._condition:
                                self._condition.wait_for(lambda:self._done or len(self._rows)>self._durable,timeout=.05)
                                begin=self._durable;rows=tuple(self._rows[begin:]);done=self._done
                            for row in rows:file.write(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')+b'\n')
                            if rows:file.flush();os.fsync(file.fileno())
                            with self._condition:
                                self._durable=begin+len(rows);self._condition.notify_all()
                                if done and self._durable==len(self._rows):return
                except BaseException as exc:self.fail(f'trace_writer_{type(exc).__name__}')
            self._writer=threading.Thread(target=writer,daemon=True,name='WgcP0TraceWriter');self._writer.start()

    def fail(self,reason:str,*,overflow:bool=False):
        with self._condition:
            if not self._error:self._error=reason[:120]
            self._overflow|=overflow;self._condition.notify_all()

    def expect(self,generation:int,ready:int,deadline:int,work:int):
        with self._condition:
            if (self.session_id is None or self._done or self._error or generation!=self._current+1 or generation>MAX_NATIVE_FRAMES or
                    (self._current and self._terminal.get(self._current,{}).get('stage')!='emit_frame') or
                    not ready<work<deadline or deadline-work!=RESERVE_TICKS or deadline-ready>3*QPC_TICKS_PER_SECOND):
                raise WgcBoundaryError('Invalid next P0 stage-trace generation/budget')
            self._current=generation;self._gen_count=0;self._expected[generation]=(ready,deadline,work);self._step=list(_INITIAL)

    def accept_line(self,line:bytes,received_at:float):
        """Reader-thread only, strict fixed ASCII format. No disk or GUI calls."""
        try:
            if not isinstance(line,bytes) or not line.endswith(b'\n') or len(line)>MAX_STAGE_LINE or not math.isfinite(received_at):raise ValueError('invalid_trace_line')
            fields=line.decode('ascii').strip().split()
            if len(fields)!=12 or fields[:2]!=['P0TRACE','1']:raise ValueError('invalid_trace_header')
            numeric=fields[2:8]+fields[10:12]
            if any(not 1<=len(x)<=20 or any(c not in '0123456789' for c in x) for x in numeric):raise ValueError('invalid_trace_integer')
            gen,seq,qpc,ready,deadline,work,a,b=(int(x) for x in numeric);stage,phase=fields[8:10]
            if any(v>(1<<64)-1 for v in (gen,seq,qpc,ready,deadline,work,a,b)) or stage not in STAGES or phase not in ('B','E','X'):raise ValueError('invalid_trace_fields')
            with self._condition:
                if len(self._rows)>=MAX_TRACE_RECORDS or self._gen_count>=MAX_GENERATION_RECORDS:
                    self._overflow=True;raise ValueError('trace_record_budget_exhausted')
                if (self.session_id is None or self._done or self._error or gen!=self._current or gen in self._terminal or
                    seq!=len(self._rows)+1 or qpc<self._last_qpc or qpc<ready or
                    (ready,deadline,work)!=self._expected.get(gen) or qpc>deadline or
                    qpc>math.ceil(received_at*QPC_TICKS_PER_SECOND) or received_at>deadline/QPC_TICKS_PER_SECOND):
                    raise ValueError('trace_identity_order_or_qpc_mismatch')
                if (stage,phase) in (('session_close','E'),('emit_frame','B')) and qpc>=work:
                    raise ValueError('trace_native_work_deadline_missed')
                if stage=='failure' and phase=='X' and a==b==0 and self._gen_count>0:
                    self._terminal[gen]={'generation':gen,'stage':'failure','sequence':seq};self._step=[]
                elif self._step and self._step[0]==('branch',''):
                    self._step.pop(0)
                    if (stage,phase)==('future_discard','X') and a>b:
                        self._step=list(_REPEAT)
                    elif (stage,phase)==('session_close','B') and a==b==0:
                        self._step=list(_TAIL)
                    else:raise ValueError('invalid_trace_branch')
                elif self._step and self._step[0]==(stage,phase) and a==b==0:
                    self._step.pop(0)
                    if (stage,phase)==('emit_frame','E'):
                        if self._step:raise ValueError('premature_emit_end')
                        self._terminal[gen]={'generation':gen,'stage':'emit_frame','sequence':seq}
                else:raise ValueError('trace_lifecycle_order_mismatch')
                row={'schema_version':TRACE_VERSION,'trace_variant':TRACE_VARIANT,'run_id':self.run_id,'session_id':self.session_id,
                    'helper_sha256':self.helper_sha256,'generation':gen,'sequence':seq,'qpc_100ns':qpc,'ready_qpc_100ns':ready,
                    'deadline_qpc_100ns':deadline,'work_deadline_qpc_100ns':work,'stage':stage,'phase':phase,'arg0':a,'arg1':b,'parent_received_at':received_at}
                self._rows.append(row)
                self._last_qpc=qpc;self._gen_count+=1;self._condition.notify_all()
            # Optional P2 signal only after validation/append, outside ledger lock.
            # Sink is a bounded nonblocking inbox; no GUI/IO on reader thread.
            if stage=='future_discard' and self._future_discard_sink is not None:self._future_discard_sink(dict(row))
        except Exception as exc:
            # Do not echo the untrusted line into a diagnostic record.
            self.fail(str(exc) if type(exc) is ValueError and str(exc).startswith(('invalid_','trace_','premature_')) else 'trace_parse_failed')
            raise WgcBoundaryError('P0 native stage trace invalid') from exc

    def check_frame_work_boundary(self,generation:int,header:str)->None:
        fields=header.split()
        with self._condition:
            expected=self._expected.get(generation)
            if (expected is None or len(fields)!=7 or fields[0]!='FRAME' or
                    not fields[6].isdigit() or int(fields[6])>=expected[2]):
                raise WgcBoundaryError('P0 FRAME capture end outside absolute work deadline')

    def wait_durable_emit(self,generation:int,timeout:float):
        if timeout<=0:raise WgcBoundaryError('P0 stage emit deadline')
        with self._condition:
            ok=self._condition.wait_for(lambda:self._error or self._done or generation in self._terminal and self._durable>=self._terminal[generation]['sequence'],timeout)
            terminal=self._terminal.get(generation,{})
            if not ok or self._error or terminal.get('stage')!='emit_frame' or self._durable<terminal.get('sequence',1<<60):
                raise WgcBoundaryError('P0 FRAME lacks durable complete native stage trace')

    def finish(self,drained:bool):
        with self._finish_lock:return self._finish(drained)

    def _finish(self,drained:bool):
        with self._condition:
            if self._manifest is not None:return self._manifest
            if self.session_id is None:return None
            self._drained=bool(drained);self._done=True;self._condition.notify_all()
        if self._writer is not None:self._writer.join(timeout=.5)
        if self._writer is not None and self._writer.is_alive():self.fail('trace_writer_close_deadline')
        with self._condition:
            rows=tuple(self._rows);durable=self._durable;terminal=list(self._terminal.values());error=self._error;overflow=self._overflow
        file=self.output/'native_stage_trace.jsonl'
        digest=hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None
        complete=bool(drained and not error and not overflow and durable==len(rows) and self._expected and len(terminal)==len(self._expected))
        report={'schema_version':TRACE_VERSION,'trace_variant':TRACE_VARIANT,'run_id':self.run_id,'session_id':self.session_id,'helper_sha256':self.helper_sha256,
                'source_plan_sha256':self.source_plan_sha256,'trace_file':'native_stage_trace.jsonl','trace_sha256':digest,'record_count':len(rows),'durable_count':durable,
                'generation_count':len(self._expected),'drained':bool(drained),'complete':complete,'overflow':overflow,'error':error,
                'last_confirmed':rows[durable-1] if durable and durable<=len(rows) else None,'terminal_generations':terminal,'trace_scope':'diagnostic_only_no_pixels'}
        path=self.output/'stage_trace_manifest.json';tmp=path.with_suffix('.tmp')
        with tmp.open('xb') as f:f.write((json.dumps(report,indent=2)+'\n').encode());f.flush();os.fsync(f.fileno())
        if path.exists():raise FileExistsError(path)
        os.replace(tmp,path)
        with self._condition:self._manifest=report
        return report


class StageHelperTransport(DirectHelperTransport):
    """Separate exact helper stderr drain; original stdout binary protocol unchanged."""
    def __init__(self,executable:Path,challenge:str,expected_sha256:str,ledger:StageTraceLedger,*,
                 job_factory:Callable[...,Any]=WindowsKillOnCloseJob,process_factory:Callable[...,Any]=subprocess.Popen):
        path=_validate_helper(executable,expected_sha256);env=dict(os.environ);env.update({'OPENSKYDIVE_WGC_CHALLENGE':challenge,'OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'-1'})
        self.ledger=ledger;self._lock=threading.Lock();self._close_lock=threading.Lock();self._stage_close_lock=threading.Lock();self._stage_transaction_lock=threading.Lock();self._closed=False;self._stage_closed=False;self._job=None;self._reader_done=threading.Event();self._reader=None
        self.process=process_factory([str(path),'--owned-session'],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            self._job=job_factory(self.process)
            def reader():
                bad=False
                try:
                    while True:
                        line=self.process.stderr.readline(MAX_STAGE_LINE+1)
                        if not line:break
                        if not bad:
                            try:self.ledger.accept_line(line,time.perf_counter())
                            except WgcBoundaryError:bad=True
                        # Continue draining after invalid record; no acceptance.
                except BaseException:self.ledger.fail('stderr_read_failed')
                finally:self._reader_done.set()
            self._reader=threading.Thread(target=reader,daemon=True,name='WgcP0StderrDrain');self._reader.start()
        except BaseException:
            self.close();raise

    def transaction(self,line:str,timeout:float):
        if not self._stage_transaction_lock.acquire(blocking=False):raise WgcBoundaryError('Concurrent P0 trace transaction')
        began=time.perf_counter()
        try:
            header,payload=super().transaction(line,timeout)
            if line.startswith('CAPTURE_STAGE ') and header.startswith('FRAME '):
                generation=int(line.split()[2]);self.ledger.check_frame_work_boundary(generation,header);self.ledger.wait_durable_emit(generation,timeout-(time.perf_counter()-began))
            return header,payload
        except BaseException:
            self.close();raise
        finally:self._stage_transaction_lock.release()

    def close(self):
        with self._stage_close_lock:
            if self._stage_closed:return
            self._stage_closed=True
        try:super().close()
        finally:
            if self._reader is not None:self._reader.join(timeout=.3)
            if self.process.poll() is not None and self._reader_done.is_set() and self.process.stderr is not None:
                try:self.process.stderr.close()
                except OSError:pass
            self.ledger.finish(self._reader_done.is_set())


class StageOwnedWgcProvider(OwnedWgcProvider):
    """Explicit P0 variant; no default runtime or old helper changes."""
    def __init__(self,helper_path:Path,guard:Any,*,expected_helper_sha256:str,run_id:str,trace_output:Path,source_plan_sha256:str,
                 allow_native_capture:bool=False,transport_factory:Callable[...,Any]|None=None,future_discard_sink:Callable[[dict],None]|None=None,**kwargs):
        self.stage_ledger=StageTraceLedger(trace_output,run_id,expected_helper_sha256,source_plan_sha256,future_discard_sink=future_discard_sink)
        self._stage_transport_managed=False
        def factory(executable,challenge,digest):
            if transport_factory is not None:return transport_factory(executable,challenge,digest)
            try:transport=StageHelperTransport(executable,challenge,digest,self.stage_ledger)
            except BaseException:
                self.stage_ledger.finish(False);raise
            self._stage_transport_managed=True
            return transport
        super().__init__(helper_path,guard,expected_helper_sha256=expected_helper_sha256,run_id=run_id,allow_native_capture=allow_native_capture,transport_factory=factory,**kwargs)
    def _new_session_id(self)->str:
        sid=super()._new_session_id();self.stage_ledger.bind_session(sid);return sid
    def _capture_command(self,ready:ReadyScene,challenge:str,remaining:float,ready_qpc:int)->str:
        deadline=math.floor(ready.deadline*QPC_TICKS_PER_SECOND);work,ms=absolute_budget(ready_qpc,deadline,int(self.clock()*QPC_TICKS_PER_SECOND))
        if not ms:raise WgcBoundaryError('P0 absolute READY work budget unavailable')
        self.stage_ledger.expect(ready.generation,ready_qpc,deadline,work)
        return f'CAPTURE_STAGE {challenge} {ready.generation} {ready_qpc} {deadline} {RESERVE_TICKS}'
    def close(self):
        try:super().close()
        finally:
            # Transport owns drain/finish. An ARM failure before transport
            # creation must still record an incomplete ledger if bound.
            if self.stage_ledger.session_id is not None and not self._stage_transport_managed:
                self.stage_ledger.finish(False)
