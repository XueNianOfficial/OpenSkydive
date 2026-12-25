"""Pure CPU loopback/queue timeout tests. No Tk or desktop control."""
import socket
import threading
import time
import pytest
from openskydive.duplex.workbench_ipc import RpcEnvelope,RpcDeadlineExceeded,recv_json_line

def test_expired_queued_request_cannot_execute_late():
    req=RpcEnvelope.create({"cmd":"reset"},.015)
    with pytest.raises(RpcDeadlineExceeded) as exc:req.wait()
    assert not exc.value.started
    calls=[]
    assert not req.run(lambda x:calls.append(x))
    assert not calls

def test_running_timeout_has_distinct_unknown_state_and_drops_late_result():
    req=RpcEnvelope.create({"cmd":"reset"},.04)
    began=threading.Event()
    result=[]
    def handler(x):
        began.set();time.sleep(.09);return {"ok":True}
    t=threading.Thread(target=lambda:result.append(req.run(handler)))
    t.start();assert began.wait(.02)
    with pytest.raises(RpcDeadlineExceeded) as exc:req.wait()
    assert exc.value.started
    t.join()
    assert result==[False]
    assert req.result.empty()

def test_normal_request_runs_once_with_explicit_error_type():
    req=RpcEnvelope.create({"cmd":"snapshot"},1)
    assert req.run(lambda x:{"ok":True,"cmd":x["cmd"]})
    assert req.wait()["cmd"]=="snapshot"
    assert not req.run(lambda _:{"ok":True})
    req=RpcEnvelope.create({"cmd":"reset"},1)
    def failed(_):raise ValueError("example")
    assert req.run(failed)
    assert req.wait()=={"ok":False,"error":"ValueError: example"}

def test_bounded_json_rejects_oversize_truncated_and_extra_data():
    for payload,limit,error in ((b'{"ok":true}',100,EOFError),
                                (b'x'*40+b'\n',16,ValueError),
                                (b'{}\n{}\n',100,ValueError)):
        a,b=socket.socketpair()
        try:
            b.sendall(payload);b.shutdown(socket.SHUT_WR)
            with pytest.raises(error):recv_json_line(a,limit)
        finally:a.close();b.close()
