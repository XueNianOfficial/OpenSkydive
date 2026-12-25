"""Headless GUI pump telemetry and scheduling regressions: no Tk or desktop."""
import queue
import threading
from time import monotonic

from openskydive.duplex.workbench_ipc import GuiRpcPump, RpcEnvelope


def test_pump_bounds_queue_and_reschedules():
    q=queue.Queue()
    scheduled=[]
    handled=[]
    for i in range(5):
        q.put(RpcEnvelope.create({"cmd":f"c{i}"},10))
    pump=GuiRpcPump(q,lambda delay,cb:scheduled.append((delay,cb)),
                    lambda req:handled.append(req["cmd"]) or {"ok":True},
                    lambda:False,max_per_tick=2,budget_ms=1000)
    pump.start()
    assert len(scheduled)==1
    scheduled.pop(0)[1]()
    assert handled==["c0","c1"] and q.qsize()==3 and len(scheduled)==1
    scheduled.pop(0)[1]()
    assert handled==["c0","c1","c2","c3"]
    d=pump.diagnostics()
    assert d["tick_count"]==2 and d["last_command"]=="c3" and d["queue_depth_approx"]==1


def test_unexpected_envelope_exception_cancels_and_keeps_timer():
    q=queue.Queue()
    scheduled=[]
    handled=[]
    class BadEnvelope:
        request={"cmd":"bad"}
        cancelled=False
        def run(self,handler):
            raise ValueError("do not expose private exception contents")
        def cancel(self):
            self.cancelled=True
    bad=BadEnvelope()
    q.put(bad)
    q.put(RpcEnvelope.create({"cmd":"good"},10))
    pump=GuiRpcPump(q,lambda delay,cb:scheduled.append(cb),
                    lambda req:handled.append(req["cmd"]) or {"ok":True},
                    lambda:False,max_per_tick=1)
    pump.start()
    scheduled.pop(0)()
    assert bad.cancelled and len(scheduled)==1
    d=pump.diagnostics()
    assert d["last_status"]=="pump_callback_exception"
    assert d["last_exception_type"]=="ValueError"
    assert "private" not in str(d)
    scheduled.pop(0)()
    assert handled==["good"] and len(scheduled)==1


def test_expired_envelope_never_executes_and_reports_status():
    q=queue.Queue()
    scheduled=[]
    q.put(RpcEnvelope({"cmd":"late"},deadline=monotonic()-1))
    pump=GuiRpcPump(q,lambda delay,cb:scheduled.append(cb),
                    lambda _:(_ for _ in ()).throw(AssertionError("expired request ran")),
                    lambda:False)
    pump.drain()
    assert pump.diagnostics()["last_status"]=="expired_or_cancelled"
    assert len(scheduled)==1


def test_heartbeat_reports_active_handler_without_gui():
    q=queue.Queue()
    q.put(RpcEnvelope.create({"cmd":"reset"},10))
    entered=threading.Event()
    released=threading.Event()
    def handler(_):
        entered.set()
        released.wait(2)
        return {"ok":True}
    pump=GuiRpcPump(q,lambda *_:None,handler,lambda:False)
    thread=threading.Thread(target=pump.drain)
    thread.start()
    try:
        assert entered.wait(.5)
        d=pump.diagnostics()
        assert d["active_command"]=="reset" and d["active_age_ms"] is not None
        assert d["last_finish_age_ms"] is None and d["tick_count"]==1
    finally:
        released.set()
        thread.join(1)
    d=pump.diagnostics()
    assert d["active_command"] is None and d["last_command"]=="reset"


def test_scheduler_failure_logged_without_recursive_retry():
    q=queue.Queue()
    attempts=[]
    def fail(delay,cb):
        attempts.append(delay)
        raise RuntimeError("Tk after failed")
    pump=GuiRpcPump(q,fail,lambda _:{"ok":True},lambda:False)
    pump.start()
    assert attempts==[8]
    assert pump.diagnostics()["schedule_exception_type"]=="RuntimeError"

