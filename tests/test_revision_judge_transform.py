"""Unit tests for a paired camera diagnostic, using only the M2 development split."""
import numpy as np
import pytest

torch=pytest.importorskip("torch")
from openskydive.revision_memory.benchmark import visible_indices
from openskydive.revision_memory.eval_transform import (
    MODES, common_worlds, difference, no_clipping, path_batch, render, sign, worlds,
)
from openskydive.revision_memory.control import ControlFactory, ControlNet
from openskydive.revision_memory.run_eval import Reading
from openskydive.revision_memory.scenario import read_cached


def test_camera_is_deterministic_and_does_not_crop_any_authored_payload():
    raw=common_worlds("dev",0,4)
    d=np.asarray([sign(p) for p in raw])
    base=np.stack([p.current for p in raw])
    inter=render(base,d,"move")
    tone=render(base,d,"tone")
    both=render(base,d,"both")
    np.testing.assert_array_equal(render(base,d,"base"),base)
    np.testing.assert_array_equal(render(inter,d,"tone"),both)
    np.testing.assert_array_equal(render(tone,d,"move"),both)
    np.testing.assert_array_equal(render(render(base,d,"horizontal"),d,"vertical"),inter)
    for i,p in enumerate(raw):
        assert abs(p.layout.x+3*d[i]-40)>=3
        before=base[i,:,p.layout.y,p.layout.x]
        after=inter[i,:,p.layout.y-2,p.layout.x+3*d[i]]
        np.testing.assert_array_equal(before,after)
        np.testing.assert_array_equal(inter[i,:,-1,8],base[i,:,-1,-1])
    for mode in MODES:
        for p in worlds(raw,mode):
            k=visible_indices(p.frames,p.elapsed_ms)
            assert read_cached(p.frames[k])==p.sides


def test_detect_silent_crop_and_bad_calibration():
    screen=np.zeros((1,3,48,80),np.uint8)
    screen[0,1,3,-1]=1
    with pytest.raises(AssertionError,match="Clipped lateral"):
        no_clipping(screen,1)
    screen[0,2,1,10]=10
    with pytest.raises(AssertionError,match="Clipped top"):
        no_clipping(screen,-1)
    with pytest.raises(AssertionError,match="calibration"):
        render(screen,[0],"move")


def test_cluster_delta_sign_and_denominator():
    result=difference([[2,2,2],[1,1,1],[0,0,0]],[[0,0,0]]*3,2)
    assert result["net"]==9 and result["base"]==18 and result["wins"]==3
    assert result["delta"]==result["lower"]==result["upper"]==0.5


def test_null_camera_intervention_repeats_physical_trace():
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        raw=common_worlds("dev",0,1)
        target=np.eye(2,dtype=np.float32)[np.asarray([p.sides for p in raw])]
        cue=np.asarray([p.cue_indices for p in raw])
        exact=Reading(cue,target,np.ones((4,2),bool),np.ones((4,2),bool),0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(16)
            controller=ControlFactory(ControlNet("full"),None,"neural","cpu")
        a=path_batch(controller,raw,"base",exact)
        b=path_batch(controller,raw,"base",exact)
        np.testing.assert_array_equal(a.actions,b.actions)
        np.testing.assert_array_equal(a.scores,b.scores)
        assert a.scalar==4 and a.direct.all() and not a.audit.any()
    finally:
        torch.set_num_threads(old)
