"""Offline Refer C viewer. Never query a model or require the private evaluation."""
import gzip
import hashlib
import json

from openskydive.tempo_viewer.__main__ import build, packed
from openskydive.tempo_viewer.refer_extension import DIGEST, PACKET


def cases():
    body = json.loads(gzip.decompress(packed(PACKET, DIGEST)))
    return {s["rank"]: s for s in body["samples"]}


def test_legacy_stays_byte_identical_and_refer_remains_offline():
    assert hashlib.sha256(build()).hexdigest() == "5e23577b670ccc4a59f7ed34f1b52fe948d264b397e4bb12f9a80c3f24c8eb04"
    doc = build(with_refer=True)
    assert b"@@REFER" not in doc and b"connect-src 'none'" in doc
    assert doc.count(b'id="referPacked"') == doc.count(b'id="refer"') == 1
    assert all(tag not in doc for tag in (b"fetch(", b"XMLHttpRequest", b"WebSocket(", b"<iframe"))


def test_lanes_are_complete_and_causal():
    total = 0
    for item in cases().values():
        assert len(item["clean"]) == 24*14
        assert item["clean"] not in list(item["annotated"].values())
        for scene in item["scenes"].values():
            assert len(scene["tiles"]) == 24*14
            for lag, branches in scene["branches"].items():
                assert branches.keys() == item["lanes"].keys()
                for key, i in branches.items():
                    total += 1
                    lane, path = item["lanes"][key], item["trails"][i]
                    turn, score, actions = lane["turn"], path["result"], path["trace"]
                    if score["intent"] in ("circle", "square"):
                        assert turn["asked"] and turn["reply_adopted"]
                    if not turn["asked"]:
                        assert not turn["reply_received"]
                    if turn["invalidated_tick"] is not None:
                        assert not turn["reply_adopted"] and not actions
                    if lane["method"] == "ncc":
                        assert lane["arm"] in ("ncc_main", "ncc_oracle")
                    for c in actions:
                        assert c["due"] == c["signed"]+int(lag)
                        assert score["permitted"] <= c["signed"] < 40
                    assert sum(c["kind"] == "move" for c in actions) == score["moves"]
                    if score["effect"] >= 0:
                        assert actions[-1]["due"] == score["effect"]
                        assert actions[-1]["kind"] in ("up", "cancel")
    assert total == 5232


def test_case_semantics():
    examples = cases()

    def outcome(rank, name, scenario="swap"):
        case = examples[rank]
        return case["trails"][case["scenes"][scenario]["branches"]["1"][name]]["result"]

    a = outcome(5, "main/raw_ask")
    b = outcome(5, "main/agree_ask")
    c = outcome(5, "ncc_main/agree_ask")
    turn = examples[5]["lanes"]["main/agree_ask"]["turn"]
    assert (a["wrong_cancel"], a["signed"], a["effect"]) == (1, 3, 4)
    assert (turn["ask_tick"], turn["reply_tick"], turn["adopted_tick"]) == (3, 15, 18)
    assert b["rejected"] and b["understood"] and not b["strict"]
    assert (c["strict"], c["moves"], c["signed"], c["effect"]) == (1, 14, 33, 34)
    assert outcome(22, "ncc_main/agree_ask")["unauthorized"]
    assert outcome(22, "ncc_main/always_ask")["strict"]
    assert outcome(4, "ncc_main/always_ask")["recovered"]
    assert outcome(0, "ncc_main/agree_ask", "remove")["absent"]
