"""Offline WGC provider tests: no DLL, process, capture item, GPU or GUI."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pytest

from openskydive.duplex import ARENA_W
from openskydive.duplex.passive_scene_runner import (
    FULL_H,WITNESS_H,WITNESS_CELL_W,WITNESS_ZERO,WITNESS_ONE,ReadyScene,
    SceneOracle,TargetBox,manifest_scenes,scene_digest,witness_hex,witness_bits,
)
from openskydive.duplex.wgc_owned_provider import (
    OwnedWgcProvider,WgcBoundaryError,WindowAttestation,BACKEND,MAX_RGB_BYTES,
)


def make_ready(published=99.8,deadline=101.0):
    spec=manifest_scenes(2,2)[0]
    oracle=SceneOracle(spec.scene_id,spec.app,spec.state,spec.page,spec.layout_family,
                       spec.font_family,(TargetBox("page_flip",(5.,5.,20.,20.)),))
    digest=scene_digest(spec,oracle)
    return ReadyScene(1,spec,oracle,digest,witness_hex(1,digest),published,deadline)


def frame_for(ready):
    image=np.full((FULL_H,ARENA_W,3),111,dtype=np.uint8)
    for i,bit in enumerate(witness_bits(ready.witness_hex)):
        image[:WITNESS_H,i*WITNESS_CELL_W:(i+1)*WITNESS_CELL_W]=WITNESS_ONE if bit else WITNESS_ZERO
    return image.tobytes()


class Guard:
    def __init__(self):
        self.live=True
        self.checked=0
    def require_live_session(self):
        if not self.live:
            raise WgcBoundaryError("External input or ownership loss")
        self.checked+=1
    def scene(self):
        self.require_live_session()


class Transport:
    def __init__(self,ready,guard,*,armed="ARMED 1000000000",mode="good"):
        self.ready=ready;self.guard=guard;self.armed=armed;self.mode=mode
        self.commands=[];self.closed=False
    def transaction(self,line,timeout):
        assert 0<timeout<=3.0
        self.commands.append(line)
        if line.startswith("ARM "):
            return self.armed,b""
        ready_ticks=int(line.split()[2])
        stamp=ready_ticks+200
        begin=ready_ticks+300;end=ready_ticks+900
        payload=frame_for(self.ready)
        if self.mode=="stale":
            stamp=ready_ticks-1
        elif self.mode=="marker":
            payload=bytes(MAX_RGB_BYTES)
        elif self.mode=="dimension":
            return f"FRAME {stamp} 1920 624 {MAX_RGB_BYTES} {begin} {end}",payload
        elif self.mode=="user":
            self.guard.live=False
        elif self.mode=="timeout":
            raise WgcBoundaryError("mock hard transport timeout")
        return f"FRAME {stamp} 960 624 {len(payload)} {begin} {end}",payload
    def close(self):
        self.closed=True


def setup(mode="good",allow=True,armed="ARMED 1000000000"):
    guard=Guard();ready=make_ready()
    owner=WindowAttestation(100,11,12,123456,80,56,960,624,220)
    t=Transport(ready,guard,armed=armed,mode=mode)
    p=OwnedWgcProvider(Path("openskydive_wgc_owned.exe"),guard,
        expected_helper_sha256="a"*64,allow_native_capture=allow,
        transport_factory=lambda *args:t,attester=lambda _:owner,clock=lambda:100.0)
    return p,t,guard,ready


def test_disabled_by_default_no_arm_or_transport():
    p,t,g,r=setup(allow=False)
    with pytest.raises(WgcBoundaryError):
        p.arm()
    assert not t.commands


def test_good_frozen_ready_proves_actual_marker_and_crops():
    p,t,g,r=setup()
    p.arm()
    result=p.capture_ready(r)
    assert result.capture_backend==BACKEND
    assert result.content_rgb.shape==(600,960,3)
    assert result.witness_rgb.shape==(24,960,3)
    assert not result.content_rgb.flags.writeable
    assert result.witness_hex==r.witness_hex
    assert result.qpc_frame_100ns>=int(r.published_at*10_000_000)
    assert len(result.rgb_sha256)==64
    assert len(t.commands)==2 and t.commands[0].split()[1:10]==["100","11","12","123456","80","56","960","624","220"]
    challenge=t.commands[0].split()[-1]
    assert len(challenge)==64 and t.commands[1].split()[1]==challenge
    p.close();assert t.closed


@pytest.mark.parametrize("mode",["stale","marker","dimension","user","timeout"])
def test_bad_capture_fails_closed_no_retry_or_fallback(mode):
    p,t,g,r=setup(mode=mode)
    p.arm()
    with pytest.raises((WgcBoundaryError,ValueError)):
        p.capture_ready(r)
    assert t.closed
    with pytest.raises(WgcBoundaryError):
        p.capture_ready(r)
    assert len(t.commands)==2


def test_qpc_calibration_mismatch_closes_before_capture():
    p,t,g,r=setup(armed="ARMED 123")
    with pytest.raises(WgcBoundaryError):
        p.arm()
    assert t.closed and len(t.commands)==1


def test_attestation_change_between_ready_requests_blocks_transport():
    p,t,g,r=setup()
    p.arm()
    p.attester=lambda _:WindowAttestation(101,11,12,123456,80,56,960,624,220)
    with pytest.raises(WgcBoundaryError):
        p.capture_ready(r)
    assert t.closed and len(t.commands)==1


def test_concurrent_capture_refused_without_second_command():
    p,t,g,r=setup()
    p.arm()
    assert p._lock.acquire(blocking=False)
    try:
        with pytest.raises(WgcBoundaryError):
            p.capture_ready(r)
        assert len(t.commands)==1
    finally:
        p._lock.release()
        p.close()


def test_expired_ready_never_requests_frame():
    p,t,g,r=setup()
    p.arm()
    expired=make_ready(published=98,deadline=99)
    with pytest.raises(WgcBoundaryError):
        p.capture_ready(expired)
    assert t.closed and len(t.commands)==1




def test_api_probe_hash_pinned_flag_only(monkeypatch):
    import openskydive.duplex.wgc_owned_provider as mod
    from types import SimpleNamespace
    seen=[]
    monkeypatch.setattr(mod,"_validate_helper",lambda path,digest:seen.append((path,digest)) or path)
    def fake_run(args,**kwargs):
        seen.append(args)
        assert args[-1]=="--probe" and "--owned-session" not in args
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"]=="-1"
        return SimpleNamespace(stdout="PROBE 1 1 1 1 1 12345\n",returncode=0)
    monkeypatch.setattr(mod.subprocess,"run",fake_run)
    result=mod.api_probe(Path("openskydive_wgc_owned.exe"),"a"*64)
    assert result["capture_item_or_device_created"] is False
    assert result["capture_item_interop_factory"] is True
    assert seen[0][1]=="a"*64



def test_native_source_has_only_owned_window_capture_path():
    root=Path(__file__).resolve().parents[1]
    code=(root/"tools/native_wgc_helper/wgc_owned_helper.cpp").read_text(encoding="utf-8-sig")
    assert "CreateForWindow(" in code and "CreateFreeThreaded(" in code
    for forbidden in ("CreateForMonitor(","GraphicsCapturePicker","SendInput(","SetForegroundWindow(","IsBorderRequired("):
        assert forbidden not in code
    probe=code[code.index("static bool probe_api("):code.index("class OwnedCapture")]
    assert "CreateForWindow(" not in probe and "D3D11CreateDevice(" not in probe and "StartCapture(" not in probe



def next_ready(old,generation,published):
    return ReadyScene(generation,old.spec,old.oracle,old.scene_digest,
                      witness_hex(generation,old.scene_digest),published,old.deadline)


def test_duplicate_ready_rejected_before_second_capture_and_closed():
    p,t,g,r=setup()
    p.arm()
    first=p.capture_ready(r)
    assert first.ready_generation==1 and first.file_sha256 is None
    with pytest.raises(WgcBoundaryError,match="Duplicate/out-of-order"):
        p.capture_ready(r)
    assert len(t.commands)==2 and t.closed


def test_out_of_order_first_ready_rejected_without_capture():
    p,t,g,r=setup()
    p.arm()
    bad=next_ready(r,2,99.85)
    with pytest.raises(WgcBoundaryError,match="Duplicate/out-of-order"):
        p.capture_ready(bad)
    assert len(t.commands)==1 and t.closed


def test_consecutive_ready_session_metadata_and_timestamp():
    p,t,g,r=setup()
    p.arm()
    first=p.capture_ready(r)
    second_ready=next_ready(r,2,99.85)
    t.ready=second_ready
    second=p.capture_ready(second_ready)
    assert first.qpc_frame_100ns<second.qpc_frame_100ns
    assert second.ready_generation==2 and first.session_id==second.session_id
    meta=second.artifact_metadata()
    assert meta["capture_backend"]==BACKEND and meta["helper_sha256"]=="a"*64
    assert meta["ready_digest"]==r.scene_digest and meta["owner"]["hwnd"]==100
    assert len(meta["witness_sha256"])==64 and len(meta["full_rgb_sha256"])==64
    assert meta["file_sha256"] is None
    p.close()


def test_duplicate_qpc_even_fresh_for_next_generation_rejected():
    p,t,g,r=setup()
    p.arm()
    first=p.capture_ready(r)
    r2=next_ready(r,2,99.800001)  # next READY is still before the old frame timestamp
    t.ready=r2
    original=t.transaction
    def duplicate(line,timeout):
        header,payload=original(line,timeout)
        fields=header.split()
        fields[1]=str(first.qpc_frame_100ns)
        return " ".join(fields),payload
    t.transaction=duplicate
    with pytest.raises(WgcBoundaryError,match="nonmonotonic WGC frame"):
        p.capture_ready(r2)
    assert t.closed


def test_second_arm_rejected_without_orphaning_active_transport():
    p,t,g,r=setup()
    p.arm()
    with pytest.raises(WgcBoundaryError):
        p.arm()
    assert not t.closed and len(t.commands)==1
    p.close()


def test_concurrent_arm_and_close_closes_unpublished_new_helper():
    import threading
    p,t,g,r=setup()
    entered=threading.Event()
    release=threading.Event()
    spawned=[]
    errors=[]
    def factory(*args):
        spawned.append(1)
        entered.set()
        assert release.wait(1)
        return t
    p.transport_factory=factory
    def arm():
        try:p.arm()
        except BaseException as exc:errors.append(exc)
    thread=threading.Thread(target=arm)
    thread.start()
    assert entered.wait(.5)
    with pytest.raises(WgcBoundaryError,match="Concurrent"):
        p.arm()
    p.close()
    release.set()
    thread.join(1)
    assert not thread.is_alive() and len(spawned)==1 and t.closed
    assert errors and not t.commands


def test_close_during_capture_never_returns_frame_after_close():
    import threading
    p,t,g,r=setup()
    p.arm()
    entered=threading.Event()
    release=threading.Event()
    original=t.transaction
    def blocked(line,timeout):
        entered.set()
        assert release.wait(1)
        return original(line,timeout)
    t.transaction=blocked
    results=[];errors=[]
    def capture():
        try:results.append(p.capture_ready(r))
        except BaseException as exc:errors.append(exc)
    thread=threading.Thread(target=capture)
    thread.start()
    assert entered.wait(.5)
    p.close()
    release.set()
    thread.join(1)
    assert not thread.is_alive() and t.closed and not results and errors




class _FakeKernelJob:
    def __init__(self,assign_ok=True):
        self.calls=[]
        self.assign_ok=assign_ok
        self.job_members={}
        self.exited=set()
    def CreateJobObjectW(self,security,name):
        self.calls.append(("create",security,name));return 0x77
    def SetHandleInformation(self,h,mask,flags):
        self.calls.append(("inherit",h,mask,flags));return True
    def SetInformationJobObject(self,h,cls,ptr,size):
        import ctypes
        from openskydive.duplex.wgc_owned_provider import _JobExtendedLimit
        info=ctypes.cast(ptr,ctypes.POINTER(_JobExtendedLimit)).contents
        self.calls.append(("limits",h,cls,info.BasicLimitInformation.LimitFlags,size))
        return True
    def AssignProcessToJobObject(self,h,child):
        self.calls.append(("assign",h,child))
        if self.assign_ok:self.job_members[h]={child}
        return self.assign_ok
    def CloseHandle(self,h):
        self.calls.append(("close",h))
        # Model the documented KILL_ON_JOB_CLOSE behavior.
        self.exited.update(self.job_members.pop(h,set()))
        return True


class _FakePipe:
    def __init__(self):
        self.writes=[];self.closed=False
    def write(self,data):self.writes.append(data)
    def close(self):self.closed=True


class _ExactFakePopen:
    _handle=0x1234
    def __init__(self):
        self.exit=None
        self.calls=[]
        self.stdin=_FakePipe();self.stdout=_FakePipe()
    def poll(self):return self.exit
    def terminate(self):self.calls.append("terminate");self.exit=1
    def kill(self):self.calls.append("kill");self.exit=1
    def wait(self,timeout):
        self.calls.append(("wait",timeout))
        return self.exit


def test_private_job_limit_noninherit_and_exact_popen_handle_only():
    from openskydive.duplex.wgc_owned_provider import WindowsKillOnCloseJob
    kernel=_FakeKernelJob()
    child=_ExactFakePopen()
    job=WindowsKillOnCloseJob(child,kernel=kernel)
    assert kernel.calls[0]==("create",None,None)
    assert kernel.calls[1]==("inherit",0x77,1,0)
    assert kernel.calls[2][:4]==("limits",0x77,9,0x2000)
    assert kernel.calls[3]==("assign",0x77,child._handle)
    job.close();job.close()
    assert kernel.calls.count(("close",0x77))==1
    assert kernel.exited=={child._handle}


def test_job_assignment_failure_closes_empty_job_and_fails_closed():
    from openskydive.duplex.wgc_owned_provider import WindowsKillOnCloseJob
    kernel=_FakeKernelJob(assign_ok=False)
    with pytest.raises(WgcBoundaryError,match="assign exact helper"):
        WindowsKillOnCloseJob(_ExactFakePopen(),kernel=kernel)
    assert ("close",0x77) in kernel.calls and not kernel.exited


def test_transport_assignment_denied_terminates_exact_child_before_arm(monkeypatch):
    import openskydive.duplex.wgc_owned_provider as mod
    child=_ExactFakePopen()
    monkeypatch.setattr(mod,"_validate_helper",lambda path,digest:path)
    launched=[]
    def spawn(args,**kwargs):
        launched.append((args,kwargs))
        return child
    def deny(process):
        assert process is child
        raise WgcBoundaryError("Job assignment denied")
    with pytest.raises(WgcBoundaryError,match="assignment denied"):
        mod.DirectHelperTransport(Path("openskydive_wgc_owned.exe"),"b"*64,"a"*64,
                                  job_factory=deny,process_factory=spawn)
    assert launched[0][0][-1]=="--owned-session" and launched[0][1]["close_fds"] is True
    assert child.calls[0]=="terminate" and child.exit==1
    assert not child.stdin.writes and child.stdin.closed and child.stdout.closed


def test_transport_close_releases_job_before_wait(monkeypatch):
    import openskydive.duplex.wgc_owned_provider as mod
    child=_ExactFakePopen()
    monkeypatch.setattr(mod,"_validate_helper",lambda path,digest:path)
    order=[]
    class Job:
        def close(self):
            order.append("job_close")
            child.exit=70
    transport=mod.DirectHelperTransport(Path("openskydive_wgc_owned.exe"),"b"*64,"a"*64,
                                        job_factory=lambda p:Job(),process_factory=lambda *a,**k:child)
    transport.close();transport.close()
    assert order==["job_close"] and child.exit==70
    assert not child.calls and not child.stdin.writes
    assert child.stdin.closed and child.stdout.closed


def test_modeled_parent_crash_job_handle_closure_kills_only_member():
    from openskydive.duplex.wgc_owned_provider import WindowsKillOnCloseJob
    kernel=_FakeKernelJob()
    child=_ExactFakePopen()
    job=WindowsKillOnCloseJob(child,kernel=kernel)
    # Parent process exits without calling transport.close: OS closes its
    # non-inheritable Job handle. Model only that documented kernel behavior.
    kernel.CloseHandle(0x77)
    assert kernel.exited=={child._handle}
    assert 0x5678 not in kernel.exited

