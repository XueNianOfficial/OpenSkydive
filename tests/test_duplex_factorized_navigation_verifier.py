from collections import defaultdict
import torch

from openskydive.duplex.listwise_navigation_data import developer_corpus
from openskydive.duplex.factorized_navigation_verifier import (
    CandidateModel, Scored, SupportModel, Vocab, candidate_batch, gate, grid, records, source_batch,
)


def test_real_candidate_weights_no_null_and_independent_heads():
    src=developer_corpus()[0]["development"]
    rec=tuple(r for r in records(src) if r.gold is not None)
    vocab=Vocab.from_training(src)
    b=candidate_batch(rec,vocab)
    assert len(b.source)==96 and b.plans.shape[1]==9
    assert torch.allclose(b.rank_pair_weight.sum(1),torch.ones(96))
    assert torch.allclose(b.validity_weight.sum(1),torch.ones(96))
    assert torch.allclose(b.validity_weight.gather(1,b.gold[:,None]).flatten(),torch.full((96,),.5))
    cm=CandidateModel(vocab.size).eval();sm=SupportModel(vocab.size).eval()
    assert not set(map(id,cm.parameters())).intersection(map(id,sm.parameters()))
    with torch.no_grad():
        r,v=cm(b.select(slice(0,2)))
        s=sm(b.source.select(slice(0,2)))
    assert r.shape==v.shape==(2,9) and s.shape==(2,4)


def test_candidate_absolute_score_does_not_read_other_plans():
    src=developer_corpus()[0]["development"];rec=records(src)
    vocab=Vocab.from_training(src)
    b=candidate_batch((rec[0],),vocab)
    cm=CandidateModel(vocab.size).eval()
    with torch.no_grad():
        _,before=cm(b)
        # Change one other plan; candidate zero unchanged. Using same padded
        # tensor shape/length avoids confounding the numerical comparison.
        other=b.plans.clone()
        other[0,1,:b.plan_len[0,1]]=1
        from dataclasses import replace
        _,after=cm(replace(b,plans=other))
    assert torch.allclose(before[0,0],after[0,0],atol=1e-6)


def toy(valid):
    return Scored("s","m","C","explicit","SEQ2","none",tuple((str(i),) for i in range(9)),
                  tuple(("wrong",) for _ in range(9)),0,tuple(range(9,0,-1)),
                  tuple(valid),(.9,.05,.03,.02))


def test_gate_counts_wrong_singletons_even_when_gold_top():
    r=toy([.95,.92,*([.1]*7)])
    g=gate((r,),.9,.9)
    assert g["faithful_gold_accepted"]==1 and g["wrong_ready_sources"]==1
    assert g["wrong_singletons_accepted"]==1 and not r.commit_authorized
    r=toy([.95,*([.1]*8)])
    out=grid((r,),select=False)
    assert out["feasible_grid_count"]>0 and out["max_zero_wrong_dev_gold"]==1
    assert out["threshold_selected"] is False


def test_gate_singleton_and_withheld_no_fallback():
    r=toy([.4,.95,*([.1]*7)])
    g=gate((r,),.9,.9)
    assert g["faithful_gold_accepted"]==0 and g["wrong_ready_sources"]==1
    assert g["withheld_wrong_list_accepted"]==1
