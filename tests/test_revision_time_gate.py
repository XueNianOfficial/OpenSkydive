"""Timestamp gates use measured input time, without access to ground truth or a clock ID."""
import numpy as np
import pytest
import torch

from openskydive.revision_memory.time_gate import GateNet,Kept,TimeGate,relative_ms,keep_streams
from openskydive.revision_memory.memory_shared import SharedNet,SharedMemory
from openskydive.revision_memory.clock_scene import make_clock_scene
from openskydive.revision_memory.time_train import table


def test_target_and_reply_are_distinct():
    t=np.array([-1040,-730])
    np.testing.assert_allclose(relative_ms(t,2),[-140,170])
    np.testing.assert_allclose(relative_ms(t,4),[-240,70])
    np.testing.assert_allclose(relative_ms(t,2,130500000),[-270.5,39.5])
    with pytest.raises(ValueError):
        relative_ms(t[::-1],2)
    with pytest.raises(ValueError):
        relative_ms(t,4,-1)
    with pytest.raises(ValueError):
        table(None,"formal")


def test_symmetric_gate_and_permutation():
    gate=TimeGate([GateNet() for _ in range(3)])
    x=np.asarray([[-210.,326.],[321.,42.],[0.,0.]])
    p=gate.votes(x)
    np.testing.assert_allclose(gate.votes(x[:,::-1]),p[:,:,::-1],atol=1e-6)
    assert p.shape==(3,3,2) and (p[2]==.5).all()
    assert sum(v.numel() for v in gate.models[0].parameters())==320


def test_uniform_uses_only_boundary_and_indices():
    samples=[Kept(None,np.array(pair),np.array([2,8]),-2000,-20,11)
             for pair in ((-1100,-650),(-1170,-700))]
    np.testing.assert_allclose(samples[0].uniform_ms(),[-1604,-416])
    gate=TimeGate([GateNet() for _ in range(3)])
    verdict,deltas,probs=gate.evaluate(samples,2,154000000)
    assert verdict[1].tolist()==[0,1]
    np.testing.assert_array_equal(deltas[2,0],deltas[2,1])
    np.testing.assert_array_equal(probs[2,0],probs[2,1])
    np.testing.assert_array_equal(deltas[0]-deltas[3],np.full((2,2),154))


def test_real_writer_gets_only_elapsed_times():
    streams=[make_clock_scene(0,1,c,"dev") for c in (0,1)]
    memory=SharedMemory(SharedNet().eval(),torch.device("cpu"),False)
    samples=keep_streams(memory,np.stack([s.frames for s in streams]),np.stack([s.elapsed_ms for s in streams]),
                         np.asarray([-int(s.times_ms[0]) for s in streams]))
    for scene,kept in zip(streams,samples):
        np.testing.assert_array_equal(kept.images,scene.frames[kept.indices])
        np.testing.assert_array_equal(kept.stamps,scene.times_ms[kept.indices])
    np.testing.assert_array_equal(samples[0].indices,samples[1].indices)
    np.testing.assert_array_equal(samples[0].uniform_ms(),samples[1].uniform_ms())
