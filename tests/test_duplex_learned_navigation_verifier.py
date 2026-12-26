import torch
from openskydive.duplex.learned_navigation_data import generate_sources
from openskydive.duplex.learned_navigation_verifier import (
    BagVerifier, SequenceVerifier, Vocab, VerifierBundle, context_category, encode_rows,
)
from tools.train_duplex_learned_navigation_verifier import choose_threshold, summary


def test_bag_order_collision_and_sequence_audit_interface():
    vocab=Vocab({"开":2,"设":3,"置":4,"终":5,"端":6})
    rows=[
        ("开设置终端",("settings","terminal"),"none","exact"),
        ("开设置终端",("terminal","settings"),"none","wrong"),
    ]
    batch=encode_rows(rows,vocab)
    assert torch.equal(batch.bag[0],batch.bag[1]) and not torch.equal(batch.plan[0],batch.plan[1])
    bag=BagVerifier()
    assert torch.equal(bag(batch)[0],bag(batch)[1])
    seq=SequenceVerifier(vocab.size)
    seq.eval()
    assert seq(batch).shape == (2,3)
    verdict=VerifierBundle(seq,vocab,1.0,1.01).score(rows[0][0],rows[0][1])
    assert verdict.status=="abstain" and not verdict.commit_authorized


def test_context_metadata_missing_tied_wrong_session_and_version():
    valid=dict(current_session="x",predecessor_session="x",current_version=2,predecessor_version=1,
               submitted_at=1,invalidated_at=2,observed_at=3)
    assert context_category(valid)=="valid"
    assert context_category(None)=="none"
    assert context_category({**valid,"invalidated_at":None})=="missing_invalidation"
    assert context_category({**valid,"observed_at":2})=="bad_clock"
    assert context_category({**valid,"predecessor_session":"y"})=="cross_session"
    assert context_category({**valid,"predecessor_version":2})=="wrong_version"
    assert context_category({**valid,"observed_at":10**1000})=="bad_clock"


def test_threshold_source_level_reject_all_if_no_safe_exact():
    from openskydive.duplex.learned_navigation_data import candidates
    src=next(x for x in generate_sources()["development"] if x.semantic_label=="explicit")
    rows=candidates(src)
    exact=next(p for p in rows if p.label=="exact")
    wrong=next(p for p in rows if p.label=="wrong")
    records=[(src,exact),(src,wrong)]
    probs=torch.tensor([[0.7,0.2,0.1],[0.8,0.1,0.1]])
    t=choose_threshold(probs,records)
    assert t>1 and summary(probs,records,t)["wrong_ready_sources"]==0
    probs=torch.tensor([[0.9,0.05,0.05],[0.7,0.2,0.1]])
    t=choose_threshold(probs,records)
    assert summary(probs,records,t)["correct_ready"]==1
    assert summary(probs,records,t)["wrong_ready_sources"]==0


def test_vocabulary_is_train_only_and_missing_context_not_label_shortcut():
    v=Vocab({"甲":2})
    b=encode_rows([("乙",("mail",),"none",None),("乙",("mail",),"missing",None)],v)
    assert b.source[0,0].item()==1 and torch.equal(b.bag[0],b.bag[1])
    assert b.context[0]==b.context[1]
