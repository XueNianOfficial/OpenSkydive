"""CPU mocks only: no actual window, input, capture, helper or process."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from openskydive.duplex import native_guard as ng
from openskydive.duplex import passive_scene_guard_probe as gp
from openskydive.duplex import wgc_owned_provider as wop
from openskydive.duplex.guard_diagnostics import GuardReason, SafetyViolationError


class Ops:
    pid=os.getpid()
    tid=11
    def __init__(self):
        self.id=ng.WindowIdentity(10,self.pid,self.tid)
        self.style=self.exstyle=0
        self.alive=False
        self.focus=(991,0,0)
        self.calls=[]
        self.bounds=gp.RECT
        self.size=gp.SIZE
        self.after_map=None
        self.after_destroy=None
        self.destroy_ok=True
        self.class_closed=False
    def focus_witness(self):return self.focus
    def identity(self, hwnd):
        self.calls.append(("identity",hwnd))
        assert hwnd==10
        return self.id if self.alive else None
    def root(self, hwnd):return hwnd
    def styles(self, hwnd):return self.style,self.exstyle
    def rect(self, hwnd):return self.bounds
    def client_size(self, hwnd):return self.size
    def visible(self, hwnd):return self.alive and bool(self.style & gp.WS_VISIBLE)
    def create_hidden(self, bounds, style, exstyle):
        self.calls.append(("create",bounds,style,exstyle))
        self.alive=True;self.style=style;self.exstyle=exstyle;return 10
    def map(self, hwnd, flags):
        self.calls.append(("map",hwnd,flags))
        self.style|=gp.WS_VISIBLE
        if self.after_map:self.after_map()
    def pump(self, hwnd):self.calls.append(("pump",hwnd))
    def destroy(self, hwnd):
        self.calls.append(("destroy",hwnd))
        if not self.destroy_ok:return False
        self.alive=False
        if self.after_destroy:self.after_destroy()
        return True
    def is_window(self, hwnd):return self.alive
    def close_class(self):
        self.class_closed=True;self.calls.append(("close_class",));return True


class Clock:
    value=0.
    def now(self):return self.value
    def sleep(self, dt):self.value+=dt


def drive(ops, input_check=lambda:None, *, attester=None, guard_factory=None):
    fixture=gp.NoActivateFixture(ops);clock=Clock()
    calls=[]
    class Guard:
        def require_live_session(self):calls.append("guard_live")
        def scene(self):calls.append("scene")
    def make(hwnd):
        assert hwnd==10 and ops.visible(hwnd)
        calls.append("register");return Guard()
    geometry=SimpleNamespace(width=gp.SIZE[0],height=gp.SIZE[1])
    def attest(guard):
        calls.append("attest");return geometry
    result=gp.run_probe(fixture,input_check,guard_factory or make,attester or attest,now=clock.now,delay=clock.sleep)
    return result,calls


def test_exact_mapping_order_and_attestation_without_activation():
    ops=Ops();result,calls=drive(ops)
    assert result.prearm_guard_pass and result.cleanup_verified and result.mapped
    assert result.postflight_focus_matches_baseline is True
    assert ops.calls[0]==("create",gp.RECT,0x80000000,0x08000080)
    assert ("identity",10) in ops.calls[:ops.calls.index(("map",10,gp.MAP_FLAGS))]
    assert ops.calls.count(("map",10,0x0257))==1
    assert ops.calls[-2:]==[("destroy",10),("close_class",)]
    assert ops.focus==(991,0,0) and not ops.alive
    assert calls==["register","guard_live","attest","guard_live","scene","attest"]
    data=result.record()
    assert data["diagnostic_only"] is True and data["training_admissible"] is False
    assert all(data[k]==0 for k in ("frames","ack_count","wgc_helper_launches","input_send_count"))
    assert "991" not in json.dumps(data)


@pytest.mark.parametrize("fault",["bad_identity","bad_geometry","initial_focus"])
def test_refuses_before_mapping_and_only_destroys_exact_identity(fault):
    ops=Ops()
    if fault=="bad_identity":ops.id=ng.WindowIdentity(10,ops.pid+1,ops.tid)
    if fault=="bad_geometry":ops.bounds=(1,1,2,2)
    if fault=="initial_focus":ops.focus=(991,10,0)
    result,calls=drive(ops)
    assert not result.prearm_guard_pass and not calls
    assert not any(c[0]=="map" for c in ops.calls)
    if fault=="bad_identity":
        assert not result.cleanup_verified and ("destroy",10) not in ops.calls
    else:assert result.cleanup_verified


def test_foreground_change_after_map_refuses_never_restores_focus():
    ops=Ops();ops.after_map=lambda:setattr(ops,"focus",(992,0,0))
    result,calls=drive(ops)
    assert not result.prearm_guard_pass and result.mapped and result.cleanup_verified and not calls
    assert result.reason_code=="foreground_or_focus_witness_changed"
    assert ops.focus==(992,0,0)
    assert result.postflight_focus_matches_baseline is False


def test_input_change_after_mapping_stops_without_attesting():
    ops=Ops()
    def input_check():
        if ops.style & gp.WS_VISIBLE:
            raise SafetyViolationError("private input detail",reason=GuardReason.INPUT_CHANGED)
    result,calls=drive(ops,input_check)
    assert not result.prearm_guard_pass and result.cleanup_verified and not calls
    assert result.reason_code==GuardReason.INPUT_CHANGED.value
    assert result.postflight_focus_matches_baseline is True
    assert "private" not in json.dumps(result.record())


def test_post_destroy_focus_change_and_cleanup_fault_never_pass():
    ops=Ops();ops.after_destroy=lambda:setattr(ops,"focus",(992,0,0))
    result,_=drive(ops)
    assert not result.prearm_guard_pass and result.cleanup_verified
    assert result.reason_code=="foreground_or_focus_witness_changed"
    assert result.postflight_focus_matches_baseline is False
    ops=Ops();ops.destroy_ok=False;result,_=drive(ops)
    assert not result.prearm_guard_pass and not result.cleanup_verified
    assert result.reason_code=="probe_cleanup_unverified"


def test_actual_prearm_guard_refuses_unregistered_intersecting_root_no_foreign_identity(monkeypatch):
    ops=Ops()
    monkeypatch.setattr(ng,"window_identity",ops.identity)
    monkeypatch.setattr(ng,"root_of",ops.root)
    monkeypatch.setattr(ng,"window_rect",lambda h:gp.RECT)
    monkeypatch.setattr(ng,"top_level_windows",lambda:[99,10])
    monkeypatch.setattr(ng,"visible_window",lambda _:True)
    monkeypatch.setattr(ng,"session_last_input_tick",lambda:123)
    monkeypatch.setattr(ng,"session_input_idle_ms",lambda:70000)
    monkeypatch.setattr(ng,"external_held_input",lambda:False)
    monkeypatch.setattr(wop,"_creation_filetime",lambda:pytest.fail("owner proof attempted past refusal"))
    def guard_factory(hwnd):
        return ng.OwnedDesktopGuard([hwnd],hwnd,ops.pid,(*gp.RECT[:2],*gp.SIZE),lambda:True,
                                   targeted_only=True,input_tick=123)
    result,_=drive(ops,guard_factory=guard_factory,attester=wop.attest_current_owned_window)
    assert not result.prearm_guard_pass and result.reason_code==GuardReason.FOREIGN_INTERSECTING_ROOT.value
    assert result.cleanup_verified and ("identity",99) not in ops.calls


def test_raw_mapping_api_passes_no_activation_no_zorder_and_no_insert_target():
    native=object.__new__(gp.Win32Ops);calls=[]
    native.set_pos=lambda *args:calls.append(args) or True
    native.map(10,gp.MAP_FLAGS)
    assert calls==[(10,None,0,0,0,0,0x0257)]
    with pytest.raises(gp.ProbeRefusal):native.map(10,gp.MAP_FLAGS & ~0x0010)
    assert len(calls)==1


@pytest.mark.parametrize("stubborn",[False,True])
def test_exact_child_timeout_terminates_only_owned_process(monkeypatch,tmp_path,stubborn):
    from openskydive.duplex import passive_scene_wgc_shard_tk as shard
    calls=[]
    monkeypatch.setattr(shard,"input_preflight",lambda expected_tick=None:(calls.append(("idle",expected_tick)) or 555))
    monkeypatch.setattr(gp,"PROBE_ROOT",tmp_path/"probe")
    class FakeProcess:
        killed=False
        def wait(self,timeout):
            calls.append(("wait",timeout))
            if timeout!=1 or (stubborn and not self.killed):raise subprocess.TimeoutExpired("test child",timeout)
            return 2
        def terminate(self):calls.append(("terminate",))
        def kill(self):self.killed=True;calls.append(("kill",))
    def popen(cmd,**kwargs):
        calls.append(("popen",cmd,kwargs["creationflags"],kwargs["cwd"]))
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"]=="-1"
        assert kwargs["stdout"] is kwargs["stderr"] or kwargs["stderr"]==subprocess.STDOUT
        assert "-m" in cmd and cmd[cmd.index("-m")+1]=="openskydive.duplex.passive_scene_guard_probe"
        assert gp.FLAG in cmd and "--helper" not in cmd and "--registry" not in cmd
        return FakeProcess()
    monkeypatch.setattr(gp.subprocess,"Popen",popen)
    result=gp.run_supervisor()
    assert result["outer_timeout"] is True and result["exit_code"]==2
    assert result["launch_state"]=="started" and result["cleanup_verified"] is True
    assert calls[:3]==[("idle",None),("idle",555),("idle",555)]
    tail=[("wait",gp.MAX_SECONDS+3),("terminate",),("wait",1)]
    if stubborn:tail.extend([("kill",),("wait",1)])
    assert calls[-len(tail):]==tail
    assert len(list((tmp_path/"probe").iterdir()))==1


@pytest.mark.parametrize("argv",[["probe"],["probe",gp.FLAG,"--worker-parent","999","--worker-input-tick","1","--worker-token","invalid"]])
def test_cli_missing_authorization_or_child_token_never_enters_native_path(monkeypatch,argv):
    monkeypatch.setattr(sys,"argv",argv)
    monkeypatch.setattr(gp,"run_supervisor",lambda:pytest.fail("no supervisor launch"))
    monkeypatch.setattr(gp,"run_worker",lambda *_:pytest.fail("no worker launch"))
    with pytest.raises(SystemExit) as exc:gp.main()
    assert exc.value.code==2

def test_raw_hidden_create_never_requests_visible_or_parent_window():
    import ctypes
    native=object.__new__(gp.Win32Ops);calls=[]
    native.c=ctypes;native.window_class=ctypes.c_int(1)
    native.registered=False;native.instance=2;native.class_name="test_class"
    native.register=lambda _:True
    native.create=lambda *args:calls.append(args) or 10
    assert native.create_hidden(gp.RECT,gp.WS_POPUP,gp.EX_STYLE)==10
    l,t,r,b=gp.RECT
    assert calls==[(0x08000080,"test_class","OpenSkydive own guard-only probe",0x80000000,
                    l,t,r-l,b-t,None,None,2,None)]
    assert not calls[0][3] & gp.WS_VISIBLE and not calls[0][0] & gp.WS_EX_TOPMOST


def test_attestation_change_and_initial_input_failure_remain_terminal():
    ops=Ops();attestations=iter([SimpleNamespace(width=gp.SIZE[0],height=gp.SIZE[1],marker=1),
                                 SimpleNamespace(width=gp.SIZE[0],height=gp.SIZE[1],marker=2)])
    result,_=drive(ops,attester=lambda _:next(attestations))
    assert not result.prearm_guard_pass and result.cleanup_verified and result.reason_code=="probe_attestation_changed"
    ops=Ops()
    def changed():raise SafetyViolationError("no user data",reason=GuardReason.INPUT_CHANGED)
    result,_=drive(ops,changed)
    assert not result.mapped and not result.prearm_guard_pass and result.cleanup_verified
    assert result.reason_code==GuardReason.INPUT_CHANGED.value and not any(c[0]=="create" for c in ops.calls)
    assert result.postflight_focus_matches_baseline is None

def test_postflight_focus_unavailable_does_not_overwrite_initial_refusal():
    ops=Ops()
    def unavailable():raise OSError("secret foreground witness")
    ops.after_destroy=lambda:setattr(ops,"focus_witness",unavailable)
    def bad_attest(_):raise SafetyViolationError("secret owner",reason=GuardReason.REGISTERED_IDENTITY_CHANGED)
    result,_=drive(ops,attester=bad_attest)
    assert not result.prearm_guard_pass and result.cleanup_verified
    assert result.reason_code==GuardReason.REGISTERED_IDENTITY_CHANGED.value
    assert result.postflight_focus_matches_baseline is None
    assert "secret" not in json.dumps(result.record())


def test_wait_error_keeps_attempted_log_identity_and_unverified_cleanup(monkeypatch,tmp_path):
    from openskydive.duplex import passive_scene_wgc_shard_tk as shard
    monkeypatch.setattr(shard,"input_preflight",lambda *a:555)
    monkeypatch.setattr(gp,"PROBE_ROOT",tmp_path/"probe")
    calls=[]
    class Broken:
        def wait(self,timeout):calls.append(("wait",timeout));raise OSError("private")
        def terminate(self):calls.append(("terminate",));raise OSError("private")
        def kill(self):calls.append(("kill",));raise OSError("private")
    monkeypatch.setattr(gp.subprocess,"Popen",lambda *a,**k:Broken())
    result=gp.run_supervisor()
    assert result["launch_state"]=="started" and result["outer_timeout"] is None
    assert result["cleanup_verified"] is False and result["wait_error"] is True and result["exit_code"] is None
    assert result["diagnostic_id"] and (gp.PROBE_ROOT/(result["diagnostic_id"]+".log")).exists()
    assert [x[0] for x in calls]==["wait","terminate","wait","kill","wait"]
    assert "private" not in json.dumps(result)


def test_popen_failure_preserves_diagnostic_id_without_claiming_no_child(monkeypatch,tmp_path):
    from openskydive.duplex import passive_scene_wgc_shard_tk as shard
    monkeypatch.setattr(shard,"input_preflight",lambda *a:555)
    monkeypatch.setattr(gp,"PROBE_ROOT",tmp_path/"probe")
    def broken(*args,**kwargs):raise OSError("private")
    monkeypatch.setattr(gp.subprocess,"Popen",broken)
    result=gp.run_supervisor()
    assert result["launch_state"]=="unverified" and result["cleanup_verified"] is False
    assert result["diagnostic_id"] and (gp.PROBE_ROOT/(result["diagnostic_id"]+".log")).exists()
    assert result["exit_code"] is None and result["outer_timeout"] is None


def test_wait_reap_budget_maximum_eight_plus_two_seconds():
    clock=Clock();calls=[]
    class Stubborn:
        def wait(self,timeout):
            calls.append(("wait",timeout));clock.sleep(timeout)
            raise subprocess.TimeoutExpired("exact",timeout)
        def terminate(self):calls.append(("terminate",));clock.sleep(.2)
        def kill(self):calls.append(("kill",));clock.sleep(.2)
    record=gp.wait_probe_child(Stubborn(),now=clock.now)
    assert record["exit_code"] is None and record["outer_timeout"] is True
    assert record["cleanup_verified"] is False
    assert 9.99<=clock.now()<=10.0000001
    assert calls[0]==("wait",8.) and [x[0] for x in calls]==["wait","terminate","wait","kill","wait"]


def test_unexpected_worker_failure_never_reports_cleanup_or_mapping_verified(monkeypatch,capsys):
    monkeypatch.setattr(sys,"argv",["probe",gp.FLAG,"--worker-parent",str(os.getppid()),
                                  "--worker-input-tick","555","--worker-token","test-token"])
    monkeypatch.setenv("OPENSKYDIVE_PREARM_PROBE_TOKEN","test-token")
    def fail(_):raise RuntimeError("private")
    monkeypatch.setattr(gp,"run_worker",fail)
    class FakeThread:
        def __init__(self,**_):pass
        def start(self):pass
    monkeypatch.setattr(gp.threading,"Thread",FakeThread)
    with pytest.raises(SystemExit) as exc:gp.main()
    assert exc.value.code==2
    record=json.loads(capsys.readouterr().out)
    assert record["phase"]=="worker_unverified" and record["mapped"] is None
    assert record["cleanup_verified"] is False and record["postflight_focus_matches_baseline"] is None
    assert "private" not in json.dumps(record)
