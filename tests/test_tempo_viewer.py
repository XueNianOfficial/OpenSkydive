"""No trained models, private prompts, desktop access or browser required."""
import base64
import gzip
import json
import struct

import pytest

from openskydive.tempo_viewer.__main__ import DATA, DIGEST, build, packed


@pytest.fixture(scope="module")
def rows():
    return json.loads(gzip.decompress(packed(DATA, DIGEST)))


def test_offline_embeds_checked_packet():
    html = build()
    assert html.count(base64.b64encode(DATA.read_bytes())) == 1
    assert b"connect-src 'none'" in html and b"@@TEMPO" not in html
    assert b"<script src" not in html and b"<iframe" not in html
    assert not any(k in html for k in (b"fetch(", b"XMLHttpRequest", b"WebSocket("))
    with pytest.raises(ValueError):
        packed(DATA, "0" * 64)


def test_all_trajectories(rows):
    assert len(rows["A"]) == 10
    assert [r["rank"] for r in rows["B"]] == list(range(144))
    for section in ("A", "B"):
        formal = section == "B"
        count = 0
        for row in rows[section]:
            lag = row["lag"]
            atlas = base64.b64decode(row["atlas"], validate=True)
            assert atlas.startswith(b"\x89PNG\r\n\x1a\n")
            width, height = struct.unpack(">II", atlas[16:24])
            assert width == 640 and height % 48 == 0
            n = width * height // (80*48)
            if formal:
                assert len(row["stage_ns"]) == 16
                assert all(len(v) == 5 and min(v) >= 0 for v in row["stage_ns"])
                assert row["edges_ns"][row["receipt"]] == 0
                assert row["edges_ns"][row["adopted"]] >= row["ready_ns"]
                assert len(row["answer"]["logits"]) == 6
            for key, group in row["branches"].items():
                hist = row["history"][str(int(key) >> 1)]
                assert len(hist["cues"]) == 2 and all(0 <= i < n for i in hist["cues"])
                assert len(group) == (4 if formal else 9)
                for t in group.values():
                    count += 1
                    assert len(t["frames"]) == 16 + lag
                    assert all(0 <= i < n for i in t["frames"])
                    sent = t["actions"]
                    assert len(sent) == 16 and set(sent) <= set("01234")
                    assert t["strict"] == (t["success"] and t["understood"])
                    if row["truth"] == "time":
                        anchor = row["receipt"] * 50 - 1000
                        index = min(range(2), key=lambda pos: abs(hist["times"][pos] - anchor))
                        assert t["target"] == hist["sides"][index]
                    if t["signed"] >= 0:
                        assert sent[t["signed"]] in "34" and t["effect"] == t["signed"] + lag
                    if formal:
                        assert len(t["vectors"]) == 16
                        for tick, i in enumerate(t["vectors"]):
                            _, logits, sensors, estimates = row["vectors"][i]
                            assert len(logits) == 5 and len(sensors) == 13
                            assert logits.index(max(logits)) == int(t["proposals"][tick])
        assert count == (4608 if formal else 90)


def test_default_and_counterexamples(rows):
    b = rows["B"]
    item = b[77]
    assert (item["receipt"], item["adopted"], item["truth"]) == (7, 9, "cancel")
    left, right = (item["branches"]["1"][k+"/raw"] for k in ("learned", "p3"))
    assert left["understood"] and right["understood"]
    assert (left["signed"], left["effect"], left["success"]) == (6, 8, 0)
    assert (right["signed"], right["effect"], right["success"]) == (9, 11, 1)
    assert b[126]["truth"] == "unsure" and b[126]["decisions"]["agree"] == "cancel"
    for rank, key, strict in ((4, "0", 1), (23, "2", 0)):
        variants = b[rank]["branches"][key]
        assert variants["learned/raw"]["strict"] == 1-strict
        assert variants["learned/agree"]["strict"] == strict
