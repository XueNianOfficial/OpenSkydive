from collections import defaultdict

import torch

from openskydive.duplex.listwise_navigation_data import developer_corpus
from openskydive.duplex.listwise_navigation_verifier import (
    GroupVerifier, ScoredList, Vocab, calibrate, encode, ranking_summary, selective_summary,
)


def test_source_group_weights_and_same_backbone_shapes():
    sources,_=developer_corpus()
    vocab=Vocab.from_training(sources["train"])
    batch,records=encode(sources["development"],vocab)
    groups=defaultdict(float)
    for w,(s,_) in zip(batch.weight.tolist(),records):
        groups[s.mother]+=w
    assert max(groups.values())-min(groups.values())<1e-5
    tiny=batch.select(slice(0,3))
    for mode in ("pointwise","listwise"):
        model=GroupVerifier(vocab.size,mode)
        model.eval()
        scores,support,raw=model(tiny)
        assert scores.shape==(3,9) and support.shape==(3,4)
        assert raw.shape==(3,8,3 if mode=="pointwise" else 1)
        if mode=="pointwise":
            assert torch.equal(scores[:,8],torch.zeros(3))


def scored(target,scores,variant="faithful"):
    plans=tuple((str(i),) for i in range(8))
    return ScoredList("synthetic","mother","A","explicit","none","SEQ2",variant,plans,
                      tuple(("wrong",) for _ in plans),target,tuple(scores),(0.95,0.02,0.02,0.01))


def test_wrong_singleton_detected_even_if_gold_top1_in_list():
    row=scored(0,[3,2.5,-2,-2,-2,-2,-2,-2,0])
    result=selective_summary((row,),0.9,2)
    assert result["gold_faithful_accepted"]==1 and result["wrong_ready_lists"]==0
    assert result["wrong_ready_sources"]==1 and result["wrong_singletons_accepted"]==1
    assert not row.commit_authorized


def test_withheld_list_and_calibration_reject_all_when_no_safe_gold():
    good=scored(0,[1,0,0,0,0,0,0,0,0])
    absent=scored(8,[2,0,0,0,0,0,0,0,0],"withheld_gold")
    data=(good,absent)
    assert ranking_summary(data)["wrong_top1_lists"]==1
    chosen=calibrate(data)["selected"]
    assert chosen["support_threshold"]>1 and chosen["gold_faithful_accepted"]==0
    assert chosen["wrong_ready_sources"]==0


def test_calibration_nonzero_when_gold_and_null_separated():
    row=scored(0,[5,-2,-2,-2,-2,-2,-2,-2,0])
    chosen=calibrate((row,))["selected"]
    assert chosen["gold_faithful_accepted"]==1 and chosen["wrong_ready_sources"]==0
