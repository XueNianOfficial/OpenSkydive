"""CPU-only guard diagnostics: fake handles, no real window queries or capture."""
import json
import os
from pathlib import Path
import queue
import threading
import time

import pytest

from openskydive.duplex import native_guard as ng
from openskydive.duplex.guard_diagnostics import (
    GuardReason, SafetyViolationError, arming_abort_reason, failure_detail, failure_summary, watchdog_input_reason,
)
from openskydive.duplex.passive_scene_wgc import WgcWriterSession, writer_worker
from openskydive.duplex.passive_scene_wgc_tk import status_event
from openskydive.duplex.wgc_owned_stage_provider import StageOwnedWgcProvider


@pytest.fixture
def scope(monkeypatch):
    pid=os.getpid()
    ids={10:ng.WindowIdentity(10,pid,22)}
    roots={10:10,99:99}
    top=[10]
    tick=[123]
    held=[False]
    live=[True]
    calls=[]
    def identity(hwnd):
        calls.append(("identity",hwnd))
        return ids.get(hwnd)
    def root_of(hwnd):
        calls.append(("root",hwnd))
        return roots.get(hwnd,0)
    monkeypatch.setattr(ng,"window_identity",identity)
    monkeypatch.setattr(ng,"root_of",root_of)
    monkeypatch.setattr(ng,"visible_window",lambda _:True)
    monkeypatch.setattr(ng,"top_level_windows",lambda:list(top))
    monkeypatch.setattr(ng,"window_rect",lambda h:(0,0,960,624) if h==10 else (2,2,7,7))
    monkeypatch.setattr(ng,"session_last_input_tick",lambda:tick[0])
    monkeypatch.setattr(ng,"external_held_input",lambda:held[0])
    monkeypatch.setattr(ng,"print_owned_surface",lambda *_:pytest.fail("pixels forbidden"))
    guard=ng.OwnedDesktopGuard([10],10,pid,(0,0,960,624),lambda:live[0],targeted_only=True,input_tick=123)
    calls.clear()
    return guard,ids,roots,top,tick,held,live,calls


def test_unregistered_direct_root_and_intersection_have_distinct_codes(scope):
    guard,_,_,_,_,_,_,calls=scope
    with pytest.raises(SafetyViolationError) as exc:guard.require_root(99)
    assert exc.value.reason is GuardReason.REGISTERED_ROOT_ABSENT
    assert calls==[("root",99)]  # no PID/TID query on unregistered HWND


def test_unregistered_overlap_fails_and_latches_even_if_popup_disappears(scope):
    guard,_,_,top,_,_,_,calls=scope
    top.insert(0,99)
    with pytest.raises(SafetyViolationError) as exc:guard.scene()
    assert exc.value.reason is GuardReason.FOREIGN_INTERSECTING_ROOT
    assert calls==[("root",99)]  # same old short-circuit, no foreign identity read
    top.remove(99)
    with pytest.raises(SafetyViolationError) as sticky:guard.scene()
    assert sticky.value.reason is GuardReason.FOREIGN_INTERSECTING_ROOT
    assert calls==[("root",99)]  # no subsequent attempt or fallback


def test_unregistered_root_below_owned_backdrop_not_inspected(scope):
    guard,_,_,top,_,_,_,calls=scope
    top.append(99)
    assert guard.scene()==((10,(0,0,960,624)),)
    assert calls==[("root",10),("identity",10)]


@pytest.mark.parametrize("changed",["missing","pid","tid"])
def test_registered_identity_unavailable_vs_changed(scope,changed):
    guard,ids,_,_,_,_,_,calls=scope
    expected=ids[10]
    if changed=="missing":del ids[10]
    else:ids[10]=ng.WindowIdentity(10,expected.pid+(changed=="pid"),expected.tid+(changed=="tid"))
    code=GuardReason.REGISTERED_IDENTITY_UNAVAILABLE if changed=="missing" else GuardReason.REGISTERED_IDENTITY_CHANGED
    with pytest.raises(SafetyViolationError) as exc:guard.scene()
    assert exc.value.reason is code
    assert calls==[("root",10),("identity",10)]
    ids[10]=expected
    with pytest.raises(SafetyViolationError) as sticky:guard.require_root(10)
    assert sticky.value.reason is code
    assert calls==[("root",10),("identity",10)]


@pytest.mark.parametrize("kind,code,expected_calls",[
    ("root",GuardReason.ROOT_NOT_EXACT,[("root",10)]),
    ("worker",GuardReason.OWNED_WORKER_NOT_LIVE,[]),
    ("input_tick",GuardReason.INPUT_CHANGED,[]),
    ("held",GuardReason.INPUT_CHANGED,[]),
])
def test_root_worker_and_input_failures_retain_short_circuits(scope,kind,code,expected_calls):
    guard,_,roots,_,tick,held,live,calls=scope
    if kind=="root":roots[10]=0
    elif kind=="worker":live[0]=False
    elif kind=="input_tick":tick[0]=124
    else:held[0]=True
    with pytest.raises(SafetyViolationError) as exc:guard.require_root(10)
    assert exc.value.reason is code
    assert calls==expected_calls


def exercise_writer(scope,tmp_path,kind):
    guard,_,_,top,tick,_,_,calls=scope
    if kind=="overlap":top.insert(0,99)
    if kind=="input":tick[0]=999
    helper_hash="a"*64
    def forbidden(*args):pytest.fail("native helper must not be created")
    provider=StageOwnedWgcProvider(Path("never-opened.exe"),guard,expected_helper_sha256=helper_hash,
          run_id="test-run",trace_output=tmp_path,source_plan_sha256="b"*64,
          allow_native_capture=True,transport_factory=forbidden)
    events=[]
    stop,armed,failed=threading.Event(),threading.Event(),threading.Event()
    session=WgcWriterSession(provider,tmp_path,"test-run",helper_hash,guard.require_live_session,stop,
              lambda stage,g,detail:events.append(status_event(stage,g,detail,time.perf_counter())))
    ready,ack=queue.Queue(maxsize=1),queue.Queue(maxsize=1)
    writer_worker(session,ready,ack,armed,failed)
    code=GuardReason.FOREIGN_INTERSECTING_ROOT if kind=="overlap" else GuardReason.INPUT_CHANGED
    assert failed.is_set() and not armed.is_set() and session.closed
    assert session.terminal_guard_reason is code and ack.empty()
    assert provider.stage_ledger.session_id is None and list(tmp_path.iterdir())==[]
    assert [r["stage"] for r in events]==["provider_arm_start","writer_failure","provider_close_start","provider_closed"]
    assert events[1]["guard_refusal"]=={"schema_version":1,"reason_code":code.value}
    assert events[1]["detail"]=="SafetyViolationError: "+code.value
    assert arming_abort_reason(GuardReason.WORKER_FAILURE,session.terminal_guard_reason)==("WGC arm guard refusal: "+code.value)
    assert calls==([("root",99)] if kind=="overlap" else [])


def test_actual_stage_provider_and_writer_gate_reports_foreign_overlap_without_helper(scope,tmp_path):
    exercise_writer(scope,tmp_path,"overlap")


def test_actual_stage_provider_and_writer_gate_reports_input_before_any_window_query(scope,tmp_path):
    exercise_writer(scope,tmp_path,"input")


def test_guard_record_is_closed_vocabulary_no_freeform_identity_or_message():
    forbidden="private-window title/12345/98765"
    exc=SafetyViolationError(forbidden)
    record=failure_detail(exc)
    assert record=={"schema_version":1,"reason_code":"other_exact_guard"}
    assert forbidden not in json.dumps(status_event("provider_failure",1,record,.1))
    assert forbidden not in failure_summary(exc)
    for bad in ({**record,"hwnd":12345},{**record,"reason_code":forbidden},{**record,"schema_version":True}):
        with pytest.raises(ValueError):status_event("writer_failure",0,bad,.1)
    assert arming_abort_reason(GuardReason.WORKER_FAILURE,None)=="WGC arm provider/writer failure"
    assert arming_abort_reason(GuardReason.INPUT_CHANGED,None)=="WGC arm stopped: external_input_or_session_tick_changed"

@pytest.mark.parametrize("condition,expected",[
    ("changed",GuardReason.INPUT_CHANGED),
    ("unavailable",GuardReason.INPUT_WITNESS_UNAVAILABLE),
    ("unchanged",None),
    ("stopped",None),
])
def test_watchdog_distinguishes_real_input_from_witness_fault_without_retry(condition,expected):
    calls=[]
    def changed():
        calls.append("query")
        if condition=="unavailable":raise OSError("private OS details must not escape")
        return condition=="changed"
    result=watchdog_input_reason(lambda:condition=="stopped",changed)
    assert result is expected
    assert calls==([] if condition=="stopped" else ["query"])
