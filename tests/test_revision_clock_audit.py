"""T1 judge logic without opening the formal text or images."""
import pytest

from openskydive.revision_memory.clock_audit_report import (
    COUNTS, HEADS, closed, decision, pair_base,
)


def test_pair_scores_do_not_collapse_to_individual_accuracy():
    items=[]
    for rank in range(2):
        for h in (1,2):
            for t in (2,4):
                for swap in (0,1):
                    for c in range(2):
                        ok=int(rank==0 or c==1)
                        items.append(dict(rank=rank,history=h,receipt=t,swap=swap,clock=c,
                                          ok=ok,truth="time",**dict.fromkeys(COUNTS,0)))
    rates,counts=closed(items)
    assert counts=={0:8,1:0}
    assert (rates["hit"],rates["both"],rates["strict"])==(24,8,1)
    with pytest.raises(AssertionError):closed(items[:-1])


def test_order_only_gate_bound_and_omitted_exchange():
    selection=[]
    for rank in range(48):
        for h in (1,2):
            for t in (2,4):
                for clock in (0,1):
                    choice={m:clock for m in HEADS}
                    choice.update(uniform=0,no_clock=0)
                    selection.append(dict(rank=rank,history=h,receipt=t,clock=clock,target=clock,**choice))
    stats,double,single=decision(selection)
    assert sum(double["uniform"].values())==0
    assert sum(double["learned"].values())==192
    assert sum(single["uniform"].values())==192
    assert all(s["n"]==384 and s["pairs"]==192 for s in stats)
    total,_=pair_base(double["learned"],double["uniform"],4)
    assert total["delta"]==1 and total["wins"]==48


def test_ambiguous_queries_report_exposure_only():
    values=[dict(rank=9,history=1,receipt=2,swap=False,clock=i,ok=-1,
                 truth="unclear",**dict.fromkeys(COUNTS,0)) for i in (0,1)]
    values[0]["post_up"]=1
    stats,_=closed(values)
    assert stats["hit"]==stats["both"]==stats["strict"]==-1
    assert stats["post_up"]==stats["post_up_messages"]==1
