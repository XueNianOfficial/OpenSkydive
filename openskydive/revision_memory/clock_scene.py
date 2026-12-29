"""T1 synthetic clock intervention. Labels and clock IDs belong to the offline judge only."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from .memory_episode import make_episode
from .scenario import Prefix, TICK_MS


SPLITS={"train":(200000,240),"dev":(201000,32),"formal":(210000,96)}
RECEIPT_TICKS=(2,4)
REFERENCE_MS=1000


def _validate(seed,split):
    if split not in SPLITS or not isinstance(seed,(int,np.integer)) or not 0<=seed<SPLITS[split][1]:
        raise ValueError("Clock scene out of range")
    return SPLITS[split][0]+int(seed)


@lru_cache(maxsize=3)
def _assignments(split):
    """One full event is stationary across the two clocks. Its identity is balanced by scene."""
    first,n=SPLITS[split]
    rng=np.random.default_rng(np.random.SeedSequence([204678,first]))
    same=rng.permutation(np.tile([0,1],n//2))
    order=np.zeros(n,np.int64)
    for held in (0,1):
        order[same==held]=rng.permutation(np.tile([0,1],n//4))
    return tuple((int(a),int(b)) for a,b in zip(same,order))


def _intervals(rng,count,duration):
    if count==0:
        if duration:raise ValueError("Nonzero interval without a frame")
        return np.empty(0,np.int32)
    if count<0 or duration<4*count:raise ValueError("Not enough time to separate frames")
    weight=rng.uniform(.2,2.2,size=count)
    return (4+rng.multinomial(int(duration-4*count),weight/weight.sum())).astype(np.int32)


def _event(rng,count,budget):
    # Same event duration and same within-event steps in both counterfactuals.
    if count==0:return np.empty(0,np.int32)
    total=int(rng.integers(4*count,min(220,budget)+1))
    return _intervals(rng,count,total)


@lru_cache(maxsize=512)
def _timelines(seed,split,groups):
    stream=_validate(seed,split)
    same,flip=_assignments(split)[seed]
    rng=np.random.default_rng(np.random.SeedSequence([204679,stream]))
    early=-900-int(rng.integers(5,81))
    late=-800+int(rng.integers(5,81))
    half=int(rng.integers(56,235))
    if same==0:
        one=early-half
        anchors=((one,2*late-one),(one,2*early-one))
    else:
        two=late+half
        anchors=((2*late-two,two),(2*early-two,two))
    start=-int(rng.integers(1800,2601))
    end=-int(rng.integers(25,56))
    (a,b),(c,d)=((event[0],event[-1]) for event in groups)
    first=_event(rng,b-a,min(v-u for u,v in anchors)-4*(c-b))
    second=_event(rng,d-c,end-max(v for _,v in anchors)-4*(23-d))
    clocks=[]
    for k,(u,v) in enumerate(anchors):
        increments=np.concatenate((_intervals(rng,a,u-start),first,
                                   _intervals(rng,c-b,v-u-int(first.sum())),second,
                                   _intervals(rng,23-d,end-v-int(second.sum()))))
        stamps=np.r_[np.int32(start),start+np.cumsum(increments,dtype=np.int32)]
        if len(stamps)!=24 or stamps[a]!=u or stamps[c]!=v or stamps[-1]!=end:
            raise AssertionError("Clock anchors changed")
        if (k==0 and u+v<=-1600) or (k==1 and u+v>=-1800):
            raise AssertionError("Unstable time target")
        clocks.append(tuple(map(int,stamps)))
    return clocks[flip],clocks[1-flip]


def make_clock_scene(seed:int,history:int,clock:int,split:str="train")->Prefix:
    """Return a judge-owned scene. Feed only frames and elapsed_ms during the online pass.

    At the fork, the selected timestamps in times_ms and the new current frame are
    visible. seed, clock, history, and all event annotations must stay outside the model.
    """
    stream=_validate(seed,split)
    if history not in (1,2) or clock not in (0,1):raise ValueError("Require opposite directions and two clocks")
    p=make_episode(stream,int(history),"regular")
    stamps=_timelines(int(seed),split,p.evidence)[int(clock)]
    return replace(p,times_ms=np.asarray(stamps,dtype=np.int32))


def time_target(p:Prefix,receipt_tick:int)->int:
    """Offline label for the start of the event closest to the utterance-relative reference."""
    if receipt_tick not in RECEIPT_TICKS:raise ValueError("Unregistered receipt tick")
    query=int(receipt_tick)*TICK_MS-REFERENCE_MS
    a,b=(abs(int(p.times_ms[event[0]])-query) for event in p.evidence)
    if a==b:raise ValueError("Ambiguous event onset")
    return int(b<a)
