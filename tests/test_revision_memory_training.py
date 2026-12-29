"""Causal bounded writer, offline supervision and visual-reader contracts."""
from io import BytesIO

import numpy as np
import pytest
import torch

from openskydive.revision_memory.memory import (
    ARMS, FORMAT, METHODS, SHAPE, FrameModel, Memory, load_memory,
)
from openskydive.revision_memory.scenario import counterfactual_matrix, make_prefix
from openskydive.revision_memory.train_memory import PAIRS, objective, teacher_targets


@pytest.fixture(scope="module")
def memory():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(112)
        model = Memory({key:FrameModel() for key in ARMS})
    yield model
    torch.set_num_threads(threads)


@pytest.mark.parametrize("repeat", [False, True])
def test_value_projection_and_ambiguity(repeat):
    p = make_prefix(0, 3, "train", repeat=repeat)
    matrix = counterfactual_matrix(p)
    unary, pair, stats = teacher_targets(matrix)
    n = len(unary)
    design = np.eye(n)[PAIRS[0]] + np.eye(n)[PAIRS[1]]
    fitted = np.linalg.lstsq(design, matrix[PAIRS], rcond=None)[0]
    diff = matrix[PAIRS] - design @ fitted
    assert np.isclose((diff**2).mean(), stats["mse"])
    assert stats["max_residual"] > .3
    assert stats["optimal_pairs"] == (4 if repeat else 1)
    assert stats["projected_ties"] == (6 if repeat else 1)
    assert stats["first_tie_optimal"] == int(not repeat)
    assert np.array_equal(np.flatnonzero(unary), np.ravel(p.evidence))
    assert np.sum(pair) == stats["optimal_pairs"]


def test_load_without_training_and_counterfactual_prefix(memory):
    bundle = BytesIO()
    torch.save({"format":FORMAT,"nets":{k:v.state_dict() for k,v in memory.nets.items()}},bundle)
    bundle.seek(0)
    clone = load_memory(bundle)
    p = make_prefix(9, 2, "dev", repeat=True)
    keep = clone.select(p.frames, p.times_ms)
    assert np.array_equal(memory.select(p.frames,p.times_ms), keep)
    logits, prob = clone.read_details(p.frames[keep], p.times_ms[keep], p.current)
    assert logits.shape == (2,2) and logits.dtype == np.float32
    assert np.all((prob>=.5)&(prob<=1))
    with pytest.raises(ValueError):
        clone.read(p.frames[keep],p.times_ms[keep[::-1]],p.current)


@pytest.mark.parametrize("method", [k for k in METHODS if k!="full"])
def test_writer_is_causal_and_uses_bounded_slots(memory, method):
    p = make_prefix(5,1,"train",repeat=True)
    fw = memory.new_writer(method)
    assert fw.state_bytes() == 23088
    for t in range(7):
        frame = p.frames[t:t+1].copy()
        fw.push(frame,p.times_ms[t:t+1])
        frame.fill(0)
    cached,stamps,ticks = fw.snapshot()
    assert np.array_equal(cached[0],p.frames[ticks[0]])
    assert np.array_equal(stamps[0],p.times_ms[ticks[0]]-p.times_ms[0])
    assert np.array_equal(memory.select(p.frames[:7],p.times_ms[:7]+3400,method),ticks[0])
    assert np.array_equal(memory.select(p.frames[:7],p.times_ms[:7],method),ticks[0])
    assert ticks[0,0]<ticks[0,1]<7
    frozen = cached.copy()
    fw.push(p.frames[7:8],p.times_ms[7:8])
    assert np.array_equal(cached,frozen)
    assert fw.state_bytes()==23088
    with pytest.raises(ValueError):
        fw.push(p.frames[7:8],p.times_ms[7:8])


def test_visible_marker_and_schedule(memory):
    for repeat in (False,True):
        for h in range(4):
            p=make_prefix(2,h,"train",repeat=repeat)
            selected=memory.select(p.frames,p.times_ms,"pixel")
            assert all(i in e for i,e in zip(selected,p.evidence))
            assert np.array_equal(memory.select(p.frames,p.times_ms,"periodic"),[8,16])
            assert np.array_equal(memory.select(p.frames,p.times_ms,"recent"),[22,23])
            assert np.array_equal(memory.select(p.frames,p.times_ms,"full"),np.arange(24))
            times=np.arange(24,dtype=np.int64)*60
            assert np.array_equal(memory.select(p.frames,times,"time"),[14,20])


def test_pair_symmetry_and_losses_train_separate_heads(memory):
    p=make_prefix(1,2,"train",repeat=True)
    unary,pair,_=teacher_targets(counterfactual_matrix(p))
    side=np.full((1,len(p.frames)),-1,np.int64)
    for slots,label in zip(p.evidence,p.sides):
        side[0,list(slots)]=label
    batch=tuple(torch.from_numpy(a) for a in
                (p.frames[None],p.current[None],side,unary[None],pair[None]))
    ij=tuple(torch.tensor(x) for x in PAIRS)
    for method,net in memory.nets.items():
        net.zero_grad(set_to_none=True)
        loss=objective(net,method,batch,ij)
        assert torch.isfinite(loss)
        loss.backward()
        for branch,active in ((net.single,method!="pair"),(net.value,method in ("pair","joint")),
                              (net.direction,method=="direct")):
            assert all((p.grad is not None)==active for p in branch.parameters())
        h=net.encode(batch[0])
        assert torch.equal(net.pair_logits(h[:,0],h[:,1]),net.pair_logits(h[:,1],h[:,0]))


def test_no_extra_retained_frame_via_alias(memory):
    frames=np.ones((3,*SHAPE),np.uint8)
    with pytest.raises(ValueError):
        memory.select(frames,np.array([0,1,1]))
    with pytest.raises(ValueError):
        memory.select(frames.astype(np.float32),np.array([0,1,2]))
