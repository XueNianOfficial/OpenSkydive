"""Tempo recovery uses only synthetic structures in unit tests."""
import gzip

import numpy as np
import pytest

from tools.tempo_recover import SLOT, capture, check_actions, check_clock, check_language, read_payload


@pytest.mark.parametrize("suffix", [b"junk", gzip.compress(b"{}"), b"\x00"])
def test_foreground_requires_a_single_member(suffix):
    good = gzip.compress(b'{"rank":7}')
    assert read_payload(good) == {"rank": 7}
    with pytest.raises(ValueError):
        read_payload(good + suffix)
    with pytest.raises(ValueError):
        read_payload(good[:-1])


def test_duplicate_keys_are_not_a_unique_observation():
    with pytest.raises(ValueError):
        read_payload(gzip.compress(b'{"x":7,"x":9}'))


def test_recovery_does_not_open_answer_key(tmp_path):
    (tmp_path/"live").mkdir()
    for i in range(144):
        (tmp_path/"live"/f"{i:03}.json.gz").write_bytes(b"")
    for name in ("lock", "items", "scene", "separation", "seal"):
        (tmp_path/f"{name}.json").write_text("{}")
    assert len(capture(tmp_path)) == 149
    (tmp_path/"live"/"144.json.gz").write_bytes(b"")
    with pytest.raises(ValueError):
        capture(tmp_path)


def _clock():
    edges = [(i-1)*SLOT for i in range(16)]
    return dict(receipt=1, delay=2, adopted=3, ready_ns=SLOT+1, start_ns=-SLOT,
                history_ns=1, write_ns=1, elapsed_ns=16*SLOT, edges_ns=edges,
                answer=dict(worker_start_ns=0, worker_done_ns=9, host_ready_ns=11),
                probe_start_ns=1, probe_done_ns=2, decide_start_ns=12,
                steps=[dict(stamps=[t+j for j in range(5)]) for t in edges])


@pytest.mark.parametrize("field,value", [("ready_ns", 2*SLOT+1), ("adopted", 2),
                                         ("probe_done_ns", 16), ("start_ns", 0)])
def test_causal_edges(field, value):
    row = _clock()
    check_clock(row)
    row[field] = value
    with pytest.raises(ValueError):
        check_clock(row)


def test_vote_or_winner_change_detected():
    from openskydive.tempo.intent import tags
    text = "放到第一次亮的那张"
    _, targets, reasons = tags(text)
    p = [1., 0., 0., 0., 0., 0.]
    row = dict(rank=0, answer=dict(logits=p, raw_token="A", raw_token_id=32, input_tokens=9,
                                   serial=4, prediction="first"),
               probe=dict(probabilities=p, seed_probabilities=[p]*3,
                          seed_predictions=["first"]*3, prediction="first", clear_probability=1.,
                          lexical_targets=targets, lexical_reasons=reasons),
               decisions=dict(raw="first", agree="first", confidence="unsure", learned="first",
                              lexical="first", reject="unsure"))
    check_language(row, text, .5, {"A": 32}, 9)
    row["probe"]["seed_predictions"][1] = "cancel"
    with pytest.raises(ValueError):
        check_language(row, text, .5, {"A": 32}, 9)


def test_reconstruction_verifies_both_proposal_and_actual():
    from openskydive.tempo.scene import BRANCHES
    from tools.tempo_recover import ARMS
    rows = [dict(rank=2, policy=p, arm=a, h=h, c=c, swap=int(s), receipt=1, ready=3,
                 answer="unsure", goal=-1, band=1, actions="0"*16, proposals="0"*16,
                 guarded="0"*16, veto="0"*16)
            for p, a in ARMS for h, c, s in BRANCHES]
    data = dict(rank=2, receipt=1, adopted=3, band=1, decisions=dict(raw="unsure", agree="unsure"),
                direction=np.zeros((4, 2, 2)), onsets=np.zeros((4, 2)), stamps=np.zeros((4, 2)),
                seen=np.zeros((3, 6), bool), episodes=rows,
                steps=[dict(scores=np.zeros((32, 4, 5)), sensors=np.zeros((32, 13)),
                            estimates=[None, None]) for _ in range(16)])
    check_actions(data)
    rows[4]["proposals"] = "3"+"0"*15
    with pytest.raises(ValueError):
        check_actions(data)
    rows[4]["proposals"] = "0"*16
    rows[9]["actions"] = "0"*7+"4"+"0"*8
    with pytest.raises(ValueError):
        check_actions(data)
