"""Safety and scheduling checks for the single synthetic session."""
from __future__ import annotations

import json
from threading import Condition
from time import perf_counter_ns
from types import SimpleNamespace

import pytest

from openskydive.revision_memory.language_cli import (
    DEFER, EXAMPLES, dispatch, public_jobs, schedule, submit_due, validate_script,
)
from openskydive.revision_memory.language_queue import VersionQueue


@pytest.mark.parametrize("bad",[
    [], [{"text":"拖动","at_ms":751}], [{"text":"保留","at_ms":True}],
    [{"text":"保留","at_ms":0,"label":0}], [{"text":" "*15,"at_ms":100}],
    [{"text":"保留","at_ms":150},{"text":"改目标","at_ms":110}],
    [{"text":"保留","at_ms":0}]*4,
])
def test_validate(bad):
    with pytest.raises(ValueError):
        validate_script(bad)


def test_equal_arrivals_cannot_leak_superseded_message():
    private_text="不应出现在记录中的要求"
    events=validate_script([{"at_ms":0,"text":private_text},{"at_ms":0,"text":"等一等"}])
    queue=VersionQueue("latest")
    fake=SimpleNamespace(lock=Condition(),queue=queue)
    now=perf_counter_ns()
    pending=list(events)
    side,_=submit_due(fake,pending,0,now,"wait",None)
    assert not pending and side==DEFER and len(queue.pending)==1
    assert queue.pending[0].version==2
    out=public_jobs(queue.rows,events,now)
    assert out[0]["status"]=="merged_unstarted"
    assert private_text not in json.dumps(out,ensure_ascii=False)


def test_scheduled_preview_can_only_move():
    for k in EXAMPLES:
        assert schedule(k)
    for side in range(3):
        assert [dispatch(a,True,"cancel",side) for a in range(5)]==([0,1,2,0,0] if side<2 else [0]*5)
        assert [dispatch(a,False,"unsure",side) for a in range(5)]==[0]*5
    assert dispatch(4,False,"cancel",DEFER)==4
