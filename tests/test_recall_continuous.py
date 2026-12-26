"""Independent CPU checks of published action journals. No browser or weights needed."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from openskydive.recall import WAIT, browser
from openskydive.recall.continuous import check_save
from openskydive.recall.continuous_audit import compare, read
from openskydive.recall.verified import Ticket, validate
from openskydive.relay import APPS, CLASSES
from openskydive.relay.model import View

DATA = Path(__file__).resolve().parents[1] / "research" / "recall"


def _visible(i):
    scores = torch.zeros(CLASSES - 1)
    scores[i] = 1
    return scores, torch.zeros(CLASSES - 1, dtype=torch.long)


@pytest.mark.parametrize(
    "page, proposal, grabs", [(True, 0, 1), (False, 0, 0), (False, WAIT, 0)]
)
def test_reuse_only_before_first_click(monkeypatch, page, proposal, grabs):
    initial = View(*_visible(12 if page else 0))
    grab = AsyncMock()
    desk = SimpleNamespace(dispatch=AsyncMock())
    monkeypatch.setattr(browser, "observe", lambda *_: _visible(0))
    steps = asyncio.run(
        browser.execute(desk, grab, None, proposal, initial_view=initial)
    )
    assert grab.await_count == grabs
    assert desk.dispatch.await_count == len(steps)
    assert [s["op"] for s in steps] == (
        [] if proposal == WAIT else ["page", "open"] if page else ["open"]
    )


def test_paired_latency_and_matching():
    fresh, reuse = (read(DATA, k) for k in ("fresh", "reuse"))
    assert compare(fresh, reuse) == json.loads(
        (DATA / "continuous-latency.json").read_text("utf8")
    )
    reuse["weights"]["delta"] = "wrong"
    with pytest.raises(ValueError, match="unmatched"):
        compare(fresh, reuse)
    fresh["runs"][0]["order"] = 1
    with pytest.raises(ValueError, match="order"):
        compare(fresh, reuse)


@pytest.mark.parametrize("mode", ["fresh", "reuse"])
def test_journals_and_clicks(mode):
    data = read(DATA, mode)
    assert len(data["runs"]) == 12
    for t in data["runs"]:
        j = t["journal"]
        assert len(j["requests"]) == 3
        assert len(j["actions"]) == len(t["rounds"]) == 10
        commands = {c["seq"]: c for c in t["commands"] if "expected" in c}
        assert len(commands) == 20
        outputs = []
        for i, (r, a) in enumerate(zip(t["rounds"], j["actions"], strict=True)):
            assert check_save(r, a)
            assert r["duplicate"] == "obsolete"
            assert r["valid"] == (r["condition"] in {"delay", "clean"})
            if r["valid"]:
                ticket = Ticket(j["run"], a["version"], i, r["goal"])
                for stamp in (r["start"], r["end"]):
                    obs = validate(j, ticket, stamp)
                    assert (
                        obs.tolist()
                        == j["readings"][a["checks"][-1]["seq"] - 1]["scores"]
                    )
            if r["condition"] == "supersede":
                change = r["revision"]
                assert j["requests"][a["version"] - 1]["invalidated_at"] == change["at"]
                assert j["requests"][a["version"]]["submitted_at"] == change["at"]
                assert any(
                    c["seq"] == change["seq"]
                    and c["event"] == 4 - r["original_role"]
                    and c["proposal"] == WAIT
                    for c in t["commands"]
                )
                assert not check_save(r, {**a, "timed_out": True})
                assert not check_save(r, {**a, "checks": a["checks"][:-1]})
                assert not check_save({**r, "intact": False}, a)
            for q in r["queries"]:
                row = commands[q]
                assert j["captures"][q - 1]["start"] >= r["end"]
                proposal = row["logits"].index(max(row["logits"]))
                assert proposal == row["proposal"] == APPS.index(row["expected"])
                outputs.append(APPS[proposal])
                assert row["opens"] == [row["expected"]] == [row["window"]]
                assert [e["event"] for e in row["events"]] in (
                    [row["expected"]],
                    [">", row["expected"]],
                )
                assert all(e["outcome"] == "applied" for e in row["events"])
        assert t["shadow"]["delta"]["proposals"] == "".join(outputs)
        for shadow in t["shadow"].values():
            assert shadow["correct"] == sum(
                a == b for a, b in zip(shadow["proposals"], outputs, strict=True)
            )
