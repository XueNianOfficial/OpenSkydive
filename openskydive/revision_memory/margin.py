"""One causal decision at tick 2. Freeze the reader and the guarded motor controller."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .control import load_controller
from .memory import load_memory
from .scenario import Episode, FIRST, WAIT, HORIZON, TICK_MS, make_prefix


ROOT = Path(__file__).resolve().parents[2]
MEMORY = ROOT/"artifacts/memory/single/39101.pt"
CONTROL = ROOT/"artifacts/control/locked_731229/full.pt"
READY = 2
PREFIXES = tuple(product((1,2), (False,True)))
EVENTS = ((FIRST, 99, 0), *product(range(4), (3,4,5), range(1,6)))
DELAY = (0,1,2)
RANGES = {"train":("train",10000,64), "dev":("dev",20000,16), "sealed":("dev",30000,32)}
SEEDS = (731250,731251,731252)
SIZE = 88
TIME = 17


def frozen():
    return load_memory(MEMORY, device="cpu"), load_controller(CONTROL, device="cpu")


def _observed_features(motor, sent):
    """Inputs only from the live motor. No scene handles or counterfactual labels."""
    sensors = torch.from_numpy(motor.last_sensors)
    swapped_permit = sensors[:,:2].sigmoid().numpy()
    hand = sensors[:,2:].softmax(-1).numpy()
    policies = torch.from_numpy(motor.last_scores).softmax(-1).numpy().reshape(len(sent),-1)
    evidence = torch.from_numpy(motor.logits).softmax(-1).numpy().reshape(len(sent),-1)
    state = motor.state[0].cpu().numpy()
    logs = np.eye(5,dtype=np.float32)[sent].reshape(len(sent),-1)
    features = np.concatenate([swapped_permit,hand,policies,evidence,state,logs,
                               motor.issued.offset[:,None]/5.0],axis=1).astype(np.float32)
    assert features.shape==(4,SIZE) and np.isfinite(features).all()
    return features


@dataclass
class PreDecision:
    # The model receives features only. The remaining fields are for offline replay.
    features: np.ndarray
    prefixes: tuple
    sent: np.ndarray
    current: np.ndarray
    motor: object
    proposal: np.ndarray


def observe(memory, factory, subset, number):
    split, first, count = RANGES[subset]
    if not 0<=number<count:
        raise ValueError("Scene outside the locked partition")
    originals = {}
    for history in (1,2):
        p = make_prefix(first+number,history,split)
        writer = memory.new_writer("learned",batch=1)
        for image, stamp in zip(p.frames,p.elapsed_ms):
            writer.push(image[None],np.array([stamp]))
        cache, stamps, _ = writer.snapshot()
        originals[history] = p,cache[0],stamps[0]+int(p.times_ms[0])
    prefixes = tuple(originals[h][0] for h,_ in PREFIXES)
    envs = [Episode(p,FIRST,swap) for p,(_,swap) in zip(prefixes,PREFIXES)]
    cache = np.stack([originals[h][1] for h,_ in PREFIXES])
    stamps = np.stack([originals[h][2] for h,_ in PREFIXES])
    prev = np.zeros(4,dtype=np.int64)
    sent = []
    for tick in range(READY+1):
        screens = np.stack([e.rgb() for e in envs])
        if tick==0:
            scores = memory.batch_read(cache,stamps,screens)
            motor = factory.batch_from_logits(scores,[FIRST]*4)
        proposal = motor(screens,np.full(4,tick*TICK_MS),prev)
        if tick<READY:
            sent.append(proposal)
            for e,a in zip(envs,proposal):
                e.advance(int(a))
            prev = proposal
    sent = np.stack(sent,axis=1)
    return PreDecision(_observed_features(motor,sent),prefixes,sent,screens,motor,proposal)


def _branch_motor(base, factory, copies):
    motor = factory.batch_from_logits(np.repeat(base.logits,copies,axis=0),
                                     np.repeat(base.request,copies))
    motor.reference = base.reference.repeat_interleave(copies,dim=0)
    motor.state = base.state.repeat_interleave(copies,dim=1)
    for name in ("offset","committed","last_ms"):
        setattr(motor.issued,name,np.repeat(getattr(base.issued,name),copies))
    return motor


def roll(snapshot, factory, pauses, events=EVENTS):
    """Branch only after observation. Simulate independent feedback and terminal effects."""
    n = len(events)
    pauses = np.asarray(pauses,dtype=np.int64)
    if pauses.shape!=(4,) or not np.isin(pauses,DELAY).all():
        raise ValueError("Choose exactly one approved duration per prefix")
    lengths = np.repeat(pauses,n)
    motor = _branch_motor(snapshot.motor,factory,n)
    envs = []
    for i,(p,(_,swap)) in enumerate(zip(snapshot.prefixes,PREFIXES)):
        for _ in events:
            episode = Episode(p,FIRST,swap)
            for a in snapshot.sent[i]:
                episode.advance(int(a))
            if not np.array_equal(episode.rgb(),snapshot.current[i]):
                raise AssertionError("Cloned prefix diverged")
            envs.append(episode)
    req,onset,lag = np.tile(np.array(events,dtype=np.int64),(4,1)).T
    available = onset+lag
    delivered = np.full(4*n,FIRST)
    for tick in range(READY,HORIZON):
        for idx in np.flatnonzero(tick==onset):
            envs[idx].revise(int(req[idx]))  # for the judge; does not modify image or transport
        newly = tick==available
        if newly.any():
            delivered[newly] = req[newly]
            motor.revise(delivered)
        if tick==READY:
            act = np.repeat(snapshot.proposal,n)
        else:
            pixels = np.stack([e.rgb() for e in envs])
            act = motor(pixels,np.full(len(envs),tick*TICK_MS),last_sent)
        waiting = (tick<READY+lengths) | ((onset<=tick)&(tick<available))
        act[waiting] = WAIT
        for e,a in zip(envs,act):
            e.advance(int(a))
        last_sent = act
    outcomes = [e.finish() for e in envs]
    def field(name):
        return np.asarray([getattr(v,name) for v in outcomes],dtype=np.int16).reshape(4,n)
    duration = np.asarray([x.effect_tick if x.success and x.effect_tick is not None else TIME
                           for x in outcomes],dtype=np.int16).reshape(4,n)
    return dict(success=field("success"),duration=duration,wrong=field("wrong"),
                early=field("early"),late=field("late"),intact=field("preserved"),
                stop_extra=field("stop_extras"),old_effects=field("old_effects"))


def enumerate_all(snapshot, factory, events=EVENTS):
    data = [roll(snapshot,factory,[d]*4,events=events) for d in DELAY]
    return {k:np.stack([a[k] for a in data],axis=1) for k in data[0]}


class MarginHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(SIZE,64),nn.SiLU(),nn.Linear(64,3*(TIME+60)))

    def forward(self, inputs):
        z = self.layer(inputs).unflatten(-1,(3,TIME+60))
        return z[...,:TIME], z[...,TIME:]


def utility(ordinary, edits, ticks):
    return .5*(ordinary+edits)-.01*ticks


def from_probabilities(when, later):
    return utility(1.-when[...,-1],later.mean(-1),when@np.arange(1,TIME+1))


def targets(data):
    return utility(data["success"][...,0],data["success"][...,1:].mean(-1),data["duration"][...,0])


def table_index(features):
    visible = features[...,2:13].argmax(-1)-5
    signed = np.rint(features[...,-1]*5).astype(np.int64)
    behind = np.minimum(2,np.abs(signed-visible))
    return 3*(features[...,0]>.5).astype(np.int64)+behind


def fit_simple(features, scores):
    fixed = int(scores.reshape(-1,3).mean(0).argmax())
    cells = table_index(features)
    table = [int(scores[cells==i].mean(0).argmax()) if np.any(cells==i) else fixed for i in range(6)]
    return fixed, np.array(table,dtype=np.int64)


def pick(features, when, later, fixed, table):
    bins = table_index(features)
    return dict(move=bins*0, wait1=bins*0+1, wait2=bins*0+2,
                lag=bins%3, table=table[bins], fixed=bins*0+fixed,
                learned=from_probabilities(when,later).argmax(-1))
