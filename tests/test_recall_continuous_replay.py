"""Offline export contract. No live desktop, models or browser required."""

import json

import pytest

from openskydive.recall.continuous_replay import export


@pytest.fixture
def sample(tmp_path):
    frames = tmp_path / "141000"
    frames.mkdir()
    captures, readings = [], []
    for n in range(1, 10):
        (frames / f"{n}.jpg").touch()
        captures.append({"seq": n, "start": n * 10, "end": n * 10 + 1})
        readings.append(
            {"seq": n, "start": n * 10 + 1, "end": n * 10 + 4, "scores": [0] * 29}
        )
    checks = [
        {"seq": 6, "at": 65, "verdict": "wait", "raw": [0, 1, 0]},
        {"seq": 7, "at": 75, "verdict": "accept", "raw": [1, 0, 0], "mismatch": 0.01},
    ]
    journal = {
        "run": "141000",
        "captures": captures,
        "readings": readings,
        "actions": [
            {"seq": 4, "draft_seq": 5, "issue": 45, "sent": 55, "checks": checks}
        ],
    }
    turn = {
        "goal": "C",
        "condition": "supersede",
        "original_role": 0,
        "revision": {"seq": 6, "at": 66, "processed": 67},
        "queries": [8, 9],
        "intact": True,
        "valid": False,
        "decision": "obsolete",
        "duplicate": "obsolete",
        "start": 76,
        "end": 77,
    }
    commands = [
        {"seq": i, "event": e, "ms": 0.2, "proposal": 12, "logits": [0.0] * 12 + [1.0]}
        for i, e in [(1, 1), (2, 2), (3, 3), (4, 5), (4, 3), (6, 4)]
    ]
    for seq, event, target in [(8, 6, "B"), (9, 3, "A")]:
        proposal = int(target == "B")
        logits = [0.0] * 13
        logits[proposal] = 3.125
        commands.append(
            {
                "seq": seq,
                "event": event,
                "proposal": proposal,
                "logits": logits,
                "ms": 0.125,
                "observe_policy_ms": 4.5,
                "observe_click_ms": 6.5,
                "steps": [{"op": "open", "xy": [10, 20], "ms": 2}],
                "events": [{"event": target, "outcome": "applied"}],
                "expected": target,
                "opens": [target],
                "window": target,
            }
        )
    shadow = {"delta": {"proposals": "BA", "correct": 2}}
    run = {"journal": journal, "commands": commands, "rounds": [turn], "shadow": shadow}
    return {"runs": [run]}


def _unpack(page):
    body = page.split('<script type="application/json" id="data">', 1)[1]
    return json.loads(body.split("</script>", 1)[0])


@pytest.mark.parametrize("mode", ["pilot", "fresh", "reuse"])
def test_offline_frame_alignment(sample, tmp_path, mode):
    if mode != "pilot":
        sample["mode"] = mode
    path = export(sample, tmp_path)
    assert path == tmp_path / "index.html"
    data = _unpack(path.read_text(encoding="utf8"))
    assert data["mode"] == mode
    run = data["sessions"][0]
    frames = run["frames"]
    assert [f["seq"] for f in frames] == list(range(1, 10))
    assert [f["group"] for f in frames] == [0] * 3 + [1] * 6
    assert [c["event"] for c in frames[3]["commands"]] == [5, 3]
    assert frames[5]["phase"] == "改口"
    assert frames[5]["check"]["verdict"] == "wait"
    assert frames[5]["commands"][0]["event"] == 4
    assert frames[6]["check"]["mismatch"] == 0.01
    assert (frames[7]["capture"], frames[7]["vision"]) == (1, 3)
    for seq, original in zip((8, 9), sample["runs"][0]["commands"][-2:], strict=True):
        assert frames[seq - 1]["commands"] == [original]
    assert run["rounds"][0]["revision"]["processed"] == 67


def test_log_text_stays_inside_json(sample, tmp_path):
    value = '</script><img src="https://example.invalid/" onerror="alert(1)">'
    sample["runs"][0]["rounds"][0]["decision"] = value
    page = export(sample, tmp_path).read_text(encoding="utf8")
    assert value not in page
    assert "innerHTML" not in page
    assert _unpack(page)["sessions"][0]["rounds"][0]["decision"] == value


def test_missing_image_prevents_partial_export(sample, tmp_path):
    (tmp_path / "141000/6.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="6.jpg"):
        export(sample, tmp_path)
    assert not (tmp_path / "index.html").exists()


@pytest.mark.parametrize("seed", ["../141000", "//host", "141000?x", ""])
def test_invalid_image_location(sample, tmp_path, seed):
    sample["runs"][0]["journal"]["run"] = seed
    with pytest.raises(ValueError, match="session ID"):
        export(sample, tmp_path)


def test_missing_query_and_misaligned_scores(sample, tmp_path):
    run = sample["runs"][0]
    run["commands"].pop()
    with pytest.raises(ValueError, match="click query"):
        export(sample, tmp_path)
    run["journal"]["readings"][0]["seq"] = 2
    with pytest.raises(ValueError, match="out-of-order"):
        export(sample, tmp_path)
