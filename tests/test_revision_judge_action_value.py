"""Synthetic CPU checks only. Never open the held-out scene range."""
import numpy as np
from openskydive.revision_memory import eval_action_value as judge


def test_read_combinations_and_branch_order():
    assert judge.TIMELINES == judge.CONDITIONS
    assert judge.PAIRS.shape == (276,2)
    assert (judge.PAIRS[:,0]<judge.PAIRS[:,1]).all()
    assert np.array_equal(judge.LOOKUP[tuple(judge.PAIRS.T)],np.arange(276))
    assert len(set(judge.TIMELINES)) == 20
    assert all(entry[1]==-1 for entry in judge.TIMELINES[:8])
    assert all(entry[2] in (2,6,8) for entry in judge.TIMELINES[8:])


def test_complete_history_and_shared_time_oracles_are_distinct():
    answers=np.zeros((4,276),dtype=np.uint8)
    answers[np.arange(4),np.arange(4)]=1
    ledger=np.zeros((4,4,20,len(judge.JUDGE)),np.int16)
    ledger[:,1,:,judge.JUDGE.index("success")]=1
    selected,reward=judge.oracle_choices(answers,ledger)
    assert np.array_equal(selected["history_oracle"],judge.PAIRS[:4])
    assert (selected["common_index_oracle"]==judge.PAIRS[0]).all()
    assert np.array_equal(reward[:,:4],20*np.eye(4,dtype=int))


def test_coverage_at_equal_utility_and_different_utility():
    ps=judge.world_list("dev",82000,1,"clear")
    for condition in judge.DOMAINS:
        altered=judge.world_list("dev",82000,1,condition)
        assert judge.inputs(altered,ps)["unique_histories"] in (1,2,3,4)
    table=np.zeros((4,4,20,len(judge.JUDGE)),np.int16)
    result=judge.diagnostics(ps,np.zeros((4,276),dtype=int),table)
    assert result["full_different"]==0 and result["full_range_total"]==0


def test_varying_seed_and_shared_baseline_aggregates():
    a=np.array([[10,20],[11,21],[12,22]])
    base=np.array([[11,20]])
    estimate=judge.contrast(a,base,1)
    assert estimate["net"]==3 and estimate["base"]==480
    assert estimate["win"]==estimate["tie"]==1
    assert estimate["loss"]==0


def test_every_main_arm_and_one_sixteenth_audits():
    for method in judge.NAMES:
        for domain in judge.DOMAINS:
            indices=judge.audit_indices(48,method,domain,0)
            assert len(indices)==(192 if method in judge.POLICIES[:2] else 12)
            assert (indices.reshape(-1,4)%4 == np.arange(4)).all()


def test_scoring_counts_history_groups_and_revisions():
    block=np.zeros((4,20,len(judge.JUDGE)),np.int16)
    c=judge.JUDGE.index("success")
    block[:,:,c]=1
    block[1,1,c]=0
    block[0,8,c]=0
    metrics=judge.scores(block,np.ones(4,bool),np.ones(4,bool))
    assert metrics["static_strict"]==1 and metrics["static_groups"]==2
    assert metrics["pre2"]==15 and metrics["pre6"]==metrics["pre8"]==16
    assert metrics["first_to_second"]==23 and metrics["second_to_first"]==24
    assert metrics["passed"]==78 and metrics["all20"]==2
