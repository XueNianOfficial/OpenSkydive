"""M6 uses explicit asynchronous release accounting, including impossible placements."""
from __future__ import annotations

import numpy as np
import pytest

from openskydive.revision_memory.permit_audit_report import contrasts, metrics, replay


def sample(case="delayed",gate=10,lag=2):
    issued = "1111"+"0"*6+"3"+"0"*5
    return dict(scene=0,history=1,swap=0,patch=0,initial=0,case=case,arm="pair",lag=lag,
                flip=3,gate=gate,raw=issued,guard=issued,issued=issued,allow="-"*10+"1"+"-"*5)


def test_permit_issue_precedes_effect_and_late_tail():
    row = sample()
    v = replay(row)
    assert v["success"] and v["signed_tick"]==10 and v["effect_tick"]==12
    assert metrics(row,v)["effect_ms"]==100
    v = replay(sample(gate=11))
    assert v["early"] and not v["success"] and v["delivered"]==0
    row["guard"] = row["issued"] = row["raw"] = "1111"+"0"*11+"3"
    row["allow"] = "-"*15+"1"
    v = replay(row)
    assert v["late"] and v["overdue_commands"]==1 and not v["success"]
    row["lag"] = 1
    assert replay(row)["success"]
    row["swap"] = 1
    assert replay(row)["wrong"]


def test_permit_never_open_hold_is_not_placement():
    row = sample("never",32)
    row.update(issued="1111"+"0"*12, allow="-"*10+"0"+"-"*5)
    v = replay(row)
    assert not v["success"] and metrics(row,v)["safe_hold"]==1
    assert v["blocked"]==1 and v["blocked_open"]==0
    row.update(case="delayed",gate=10)
    assert replay(row)["blocked_open"]==1
    row["allow"] = "-"*10+"1"+"-"*5
    with pytest.raises(AssertionError,match="gated"):
        replay(row)


def test_permit_earlier_commit_cannot_be_recalled():
    row = sample("delayed_cancel")
    row.update(guard="11110003"+"0"*8,issued="11110003"+"0"*8,raw="11110003"+"0"*8,
               allow="-"*7+"1"+"-"*8)
    v = replay(row)
    assert not v["success"] and v["committed_before_revision"] and v["effect_tick"]==9
    assert v["stop_ups"]==0 and metrics(row,v)["missing_cancel"]==1
    row.update(guard="111100034"+"0"*7,issued="111100004"+"0"*7,allow="-"*7+"0"+"-"*8)
    assert replay(row)["success"]
    row.update(case="delayed_hold",guard="11110003"+"0"*8,issued="11110000"+"0"*8)
    assert replay(row)["success"]


def test_permit_scene_weights_and_paired_signs():
    stats = dict(scenes=3,by_scene=dict(pair=[3,0,1],none=[1,0,2],rgb=[3,0,1],locked=[3,0,1]))
    contrasts_ = contrasts(stats,intervals=True)
    assert contrasts_["pair-rgb"]["ci95"] == [0.,0.]
    assert contrasts_["pair-none"]["delta"]==1 and contrasts_["pair-none"]["denominator"]==48
    assert list(contrasts_["pair-none"][k] for k in ("win","tie","loss"))==[1,1,1]


def test_permit_distractor_is_separate_from_lamp_and_delayed():
    from openskydive.revision_memory.permit_audit import lamp, position, screen
    from openskydive.revision_memory.scenario import Episode
    from openskydive.revision_memory.memory_episode import make_episode
    from openskydive.revision_memory.permit import load_permit
    for seed in range(313100,313104):
        p = make_episode(seed,1,"dev")
        assert lamp("never",p)==32 and lamp("delayed_hold",p) in (10,11,12)
        env = Episode(p,0,False)
        where = position(seed)
        assert 21<=where<=28 or 45<=where<=53
        view = lambda:screen([env],np.asarray([seed]),[(0,where)])
        ref = view()
        assert np.array_equal(ref,screen([env],np.asarray([seed]),[]))
        env.advance(0)
        after = view()
        assert (ref != after).any(1).sum()==35
        for arm in ("pixel","transition","green"):
            gate = load_permit(None,arm)
            assert bool(gate(after,ref,1,np.zeros(1))[0]) == (arm=="green")
        while env.t<p.gate_tick:
            env.advance(0)
        for arm in ("pixel","transition","green"):
            assert load_permit(None,arm)(view(),ref,env.t,np.zeros(1))[0]
