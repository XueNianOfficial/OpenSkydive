"""Injected return order and ownership tests. No inference process or external files."""
import pytest

from openskydive.revision_memory.language_queue import Lease, POLICIES, VersionQueue


def reply(ready,prediction):
    return dict(host_ready_ns=ready,prediction=prediction)


@pytest.mark.parametrize("policy", POLICIES)
def test_late_old_result_never_reenables_release(policy):
    q=VersionQueue(policy)
    q.send("cancel",1)
    original=q.take(2)
    q.send("hold",3)
    replacement=q.take(4)
    assert q.returned(replacement,reply(5,"hold"),6)
    assert q.ready(4,6)=="hold"
    assert q.returned(original,reply(8,"cancel"),9)
    assert q.ready(5,10) is None
    assert q.accepted==2 and q.rows[0]["accepted_tick"] is None


@pytest.mark.parametrize("policy", POLICIES)
def test_new_input_beats_already_readable_but_unadopted_result(policy):
    q=VersionQueue(policy)
    q.send("first",1)
    old=q.take(2)
    q.returned(old,reply(4,"first"),4)
    q.send("second",4)
    q.send("hold",4)
    assert q.ready(5,4) is None and q.waiting
    assert q.rows[0]["accepted_tick"] is None


@pytest.mark.parametrize(("policy","expected"),[("fifo",[2,3]),("latest",[3]),("preserve",[3,2])])
def test_only_unstarted_may_be_merged(policy,expected):
    q=VersionQueue(policy)
    q.send("one",0)
    current=q.take(0)
    q.send("two",1)
    q.send("three",2)
    assert current is q.active[1] and q.rows[0]["superseded_ns"] is None
    q.returned(current,reply(3,"first"),3)
    assert q.ready(2,3) is None
    actual=[]
    for t in range(4,4+len(expected)):
        task=q.take(t)
        actual.append(task.version)
        q.returned(task,reply(t,"hold" if task.version==3 else "cancel"),t)
        got=q.ready(5,t)
        assert got==("hold" if task.version==3 else None)
    assert actual==expected and not q.waiting
    assert q.accepted==3 and q.take(10) is None
    assert (q.rows[1]["superseded_ns"] is not None)==(policy=="latest")


def test_wrong_lease_and_duplicate_rejected():
    q=VersionQueue("fifo")
    q.send("first",1)
    original=q.take(2)
    copy=Lease(original.version,original.text)
    assert not q.returned(copy,reply(3,"second"),3)
    assert q.waiting and q.ready(1,4) is None
    assert q.returned(original,reply(5,"first"),6)
    assert q.ready(2,5) is None
    assert q.ready(3,6)=="first"
    assert not q.returned(original,reply(7,"second"),7)
    assert q.ready(4,7) is None and q.rejected==2 and not q.waiting
