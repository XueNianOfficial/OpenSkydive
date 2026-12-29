"""Development-only protocol tests. No checkpoint or reserved-split access."""
from dataclasses import replace

import numpy as np
import pytest


torch = pytest.importorskip("torch")
from openskydive.revision_memory.benchmark import Result
from openskydive.revision_memory.control import ControlFactory, ControlNet
from openskydive.revision_memory.run_eval import (
    JUDGE, NONE, alignment, compare, encode, evaluate_arm, group_stats, replay,
    samples_for, seed_reuse, select_audit,
)
from openskydive.revision_memory.scenario import FIRST, LEFT, WAIT


def test_primary_is_reconstructed_from_its_own_inputs():
    ps = samples_for("dev",1,False)
    p = ps[0]
    for fault in (
        replace(ps[1], times_ms=ps[1].times_ms-1),
        replace(ps[1], current=255-ps[1].current),
        replace(ps[1], frames=255-ps[1].frames),
        replace(ps[1], commands=tuple([0]*len(p.commands))),
    ):
        with pytest.raises(AssertionError):
            alignment([p,fault,*ps[2:]])
    # No fill-forward once a screen has appeared. Replaying all waits is a hold, not a placement.
    v = replay(p, FIRST, False, [WAIT]*16)
    assert len(v)==len(Result.__dataclass_fields__)
    assert v[JUDGE.index("success")]==0 and v[JUDGE.index("effect_tick")]==NONE


def test_cluster_sampling_uses_signed_integer_differences():
    a = [[1,1],[2,0],[0,2]]
    b = [[2,1],[1,1],[0,1]]
    same = compare(a,b)
    assert same["ties"]==2 and same["ci_low"]==same["delta"]==same["ci_high"]==0.0
    better = compare([[2,2,2]],[[0,0,0]])
    assert better["delta"]==better["ci_low"]==better["ci_high"]==1
    assert better["denominator"]==6
    for offset in range(32):
        idx = select_audit(48*32,offset)
        assert len(set(idx))==96
        assert np.array_equal(np.sort(idx//16),np.arange(96))
        assert np.array_equal(np.bincount(idx%16),[6]*16)


def test_discrete_cache_does_not_share_truth_and_detects_mismatch():
    prior = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        ps = samples_for("dev",1,False)
        read = encode(None,ps,"visible_read")
        assert read.correct.all()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(172)
            factory = ControlFactory(ControlNet("full"),None,"neural","cpu")
        main = evaluate_arm(factory,ps,read,verify_scalar=True)
        assert main.direct.all() and main.scalar==2
        pool = seed_reuse(read,main)
        assert len(pool)==8
        guess = encode(None,ps,"constant")
        reused = evaluate_arm(factory,ps,guess,reuse=pool)
        independent = evaluate_arm(factory,ps,guess)
        assert not reused.direct.any() and reused.audit.sum()==2
        assert np.array_equal(reused.scores,independent.scores)
        assert np.array_equal(reused.actions,independent.actions)
        assert not group_stats(reused)["sixteen"]
        with pytest.raises(AssertionError,match="No reuse"):
            evaluate_arm(factory,ps,read,revision=4,reuse=pool)
        pool[0,0,0][0][0] = (int(pool[0,0,0][0][0])+1)%5
        with pytest.raises(AssertionError,match="Reuse audit mismatch"):
            evaluate_arm(factory,ps,guess,reuse=pool)
    finally:
        torch.set_num_threads(prior)
