"""A small cross-section of the archived simulated timelines."""

import gzip
import json

import pytest

from openskydive.flow import budget as b


def test_queue_replays_against_fixed_arrival_baseline():
    with gzip.open(b.ev.DATA / "budget.json.gz", "rt") as f:
        report = json.load(f)
    assert report["prior"] == b.ev.sha256(b.BASE.read_bytes()).hexdigest()
    with gzip.open(b.BASE, "rt") as f:
        baseline = json.load(f)["runs"][0]["groups"]["rapid/four"]
    seed, visual, _, clocks = next(b.d.experiments())
    assert seed == report["runs"][0]["seed"]
    _, x, y = next(b.delivery.worlds())
    obs = b.delivery.visual(x, visual)
    stream = b.build(obs, clocks["four"], "arrival")
    group = report["runs"][0]["groups"]["rapid/four"]
    for mode, expected in zip(
        b.MODES,
        [(11704, 8120, 908.4199), (8180, 8078, 28.38975), (8176, 8076, 15.134)],
        strict=True,
    ):
        zero = group["0/0/" + mode]
        assert zero["actions"] == baseline["arrival_actions"]
        assert zero["score"] == baseline["arrival"]["scores"]["8000"]
        row = group["0/16000/" + mode]
        replay = b.evaluate(x, y, stream, 16000, mode, None, {}, row)
        assert replay == row
        stats = row["timing"]
        assert stats["commands"] == 752
        assert (
            stats["processed"],
            stats["finished_in_window"],
            stats["command_wait_ms"][1],
        ) == expected
        assert stats["processed"] + stats["dropped"] == stats["arrivals"]
    with pytest.raises(ValueError, match="unaligned"):
        b.evaluate(
            x,
            y,
            stream,
            16000,
            "latest",
            None,
            {},
            {"actions": baseline["arrival_actions"]},
        )
