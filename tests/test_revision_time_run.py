"""Time routing safety without trained weights, GPU, clock sleeps or sealed messages."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.revision_memory.clock_scene import make_clock_scene
from openskydive.revision_memory.time_gate import Kept,METHODS
from openskydive.revision_memory.time_offset import select_offset
from openskydive.revision_memory.time_run import ClockBatch,BATCH,STREAMS
from openskydive.revision_memory.time_worker import LABELS,PROMPT_SHA
from openskydive.revision_memory.language_worker import PROMPT_SHA as OLD_PROMPT


class Stub:
    def batch_read(self,images,stamps,rgb):
        return np.zeros((len(images),2,2),np.float32)

    def batch_from_logits(self,logits,requests):
        self.revise(requests)
        self.history=[]
        return self

    def revise(self,goals):
        self.targets=np.array(goals)

    def __call__(self,rgb,clock,last):
        self.history.append(last.copy())
        self.last_proposal=np.where(self.targets==1,2,1)
        self.last_scores=np.zeros((BATCH,4,5),np.float32)
        return self.last_proposal.copy()


class ReadClock:
    def __init__(self):
        self.calls=[]

    def evaluate(self,cache,r,delay):
        self.calls.append((r,delay))
        return (np.array([[0,1,0,1],[1,0,1,0],[0,0,0,0],[1,1,1,1]]),
                np.zeros((4,4,2)),np.ones((4,4,3,2))*.5)

    def votes(self,x):
        return np.full((len(x),3,2),.5)


def create():
    scenes=[make_clock_scene(1,h,c,"dev") for h,c in STREAMS]
    k=Kept(np.zeros((2,3,48,80),np.uint8),np.array([-1400,-800]),np.array([2,9]),-2000,-50,24)
    stub=Stub()
    return ClockBatch(stub,stub,(scenes,[k]*4,0),2)


def test_wait_and_target_switch_keep_actual_commands():
    b=create()
    query=ReadClock()
    for i in range(16):
        b.step(query,"time" if i==5 else None,137000000 if i==5 else None)
    assert query.calls==[(2,137000000)]
    rows=b.episodes(query,137000000)
    assert len(rows)==BATCH
    for i,e in enumerate(rows):
        assert e["role"] in METHODS
        assert e["actions"][:5]==[1,1,0,0,0]
        assert e["actions"][5]==1+e["goal"] and e["goal"]==e["selection"]
        assert e["pending"]==[False]*2+[True]*3+[False]*11
        assert e["no_clock"]==0
        assert [x[i] for x in b.motor.history]==[0]+e["actions"][:-1]


@pytest.mark.parametrize("answer",["first","second","hold","cancel","unsure",None])
def test_non_temporal_request_cannot_use_clock_gate_while_acting(answer):
    b=create()
    gate=ReadClock()
    for i in range(16):
        b.step(gate,answer if i==4 else None,107000000 if i==4 else None)
    assert not gate.calls
    if answer in ("unsure",None):
        assert all((r[2]==0).all() for r in b.log[2:])
    else:
        assert np.all(b.goals==LABELS.index(answer))


def test_reject_early_and_repeated_answers():
    b=create()
    gate=ReadClock()
    with pytest.raises(ValueError):
        b.step(gate,"second",0)
    b.step(gate)
    b.step(gate)
    b.step(gate,"first",0)
    with pytest.raises(ValueError):
        b.step(gate,"second",1)
    assert PROMPT_SHA!=OLD_PROMPT and LABELS==("first","second","hold","cancel","time","unsure")


def test_offset_ties_and_tie_breakers():
    assert select_offset([[-100,100]], [0])["offset_ms"]==0
    assert select_offset([[-100,100]], [1])["offset_ms"]==1
    # Equally good +/-1 ms, whereas zero fails on both.
    assert select_offset([[-3,1],[-1,1]], [0,1])["offset_ms"]==-1
