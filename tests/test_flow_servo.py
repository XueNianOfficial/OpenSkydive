"""Offline timing and causal controls for closed-loop relative movement."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

import pytest

from openskydive.flow import servo
from openskydive.flow.servo_control import (
    POLICIES,
    Controller,
    on_target,
)
from openskydive.flow.servo_pixels import read_pointer, render


@pytest.fixture(scope="module")
def archive():
    path = Path(__file__).resolve().parents[1] / "research/flow/servo.json.gz"
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert json.loads(json.dumps(servo.experiment())) == data
    return data["cases"]


def test_capture_precedes_action_even_when_delivery_is_later(monkeypatch):
    seen = []
    original = Controller.observe

    def collect(self, source, image):
        seen.append((source, read_pointer(image, "hotspot")))
        original(self, source, image)

    monkeypatch.setattr(Controller, "observe", collect)
    trial = servo.Trial("lag", (3, 8), 75, (3, 4), ((40, 30),) * 8)
    result = servo.simulate(trial, POLICIES["hotspot"])
    assert seen == list(
        enumerate([trial.start] * 2 + [result["positions"][i] for i in (0, 0, 1, 1, 2)])
    )
    assert result["positions"] == [(34, 28), (38, 30), (40, 30)]


def test_stale_frame_applies_only_unseen_deltas():
    controller = Controller((0, 0), POLICIES["hotspot"])
    image = render((25, 20), (0, 0), "hotspot")
    controller.observe(0, image)
    assert controller.decide(0) == (25, 20)
    controller.observe(1, image)
    assert controller.estimate() == (25, 20)
    controller.observe(2, render((25, 20), (20, 22), "hotspot"))
    assert controller.estimate() == (20, 22)
    assert controller.decide(2) == (5, -2)
    assert controller.estimate() == (25, 20)
    with pytest.raises(ValueError):
        controller.observe(2, image)
    with pytest.raises(ValueError):
        controller.decide(0)


def test_unreadable_pointer_or_target_blocks_click():
    for image in (
        render(None, (10, 10), "hotspot"),
        render((10, 10), (10, 10), "hidden"),
    ):
        controller = Controller((10, 10), POLICIES["local"])
        controller.observe(5, render((10, 10), (10, 10), "hotspot"))
        controller.observe(6, image)
        assert controller.decide(6) is False


def test_forecast_uses_elapsed_frames_and_cropped_fallback():
    controller = Controller((12, 12), POLICIES["local"])
    for t in (2, 5):
        controller.observe(t, render((16 + 3 * t, 20), (12, 12), "hotspot"))
    assert controller.aim(7) == (37, 20)
    assert (controller.full, controller.crops) == (2, 1)


def test_exact_and_uncalibrated_static_controls(archive):
    assert len(archive) == 96 * 6
    for case in archive:
        if case["scene"] == "exact":
            assert all(r["outcome"] == "hit" for r in case["runs"].values())
        if case["scene"] == "static":
            runs = case["runs"]
            assert len({tuple(r["positions"][0]) for r in runs.values()}) == 1
            assert runs["hotspot"]["outcome"] == "hit"
            assert runs["hidden"]["moves"][1:] == [[0, 0], [0, 0]]


def test_change_after_last_evidence_cannot_change_actions(archive):
    for i in range(0, len(archive), 6):
        motion, vanish = archive[i + 2], archive[i + 5]
        assert motion["targets"][:-1] == vanish["targets"][:-1]
        assert vanish["targets"][-1] is None
        for name, row in motion["runs"].items():
            other = vanish["runs"][name]
            assert other["outcome"] == ("miss" if row["click"] else "abstain")
            for key in ("moves", "positions", "sources", "click", "full", "crops"):
                assert row[key] == other[key]


def test_scores_sources_and_local_equivalence(archive):
    for case in archive:
        runs = case["runs"]
        guard, local = runs["guard"], runs["local"]
        assert all(guard[k] == local[k] for k in guard if k not in ("full", "crops"))
        assert guard["full"] == 7 - len(case["drops"])
        assert local["full"] < guard["full"] and local["crops"] == guard["full"] - 1
        if case["scene"] == "drop":
            assert not guard["click"] and guard["moves"] == runs["lead"]["moves"]
        for row in runs.values():
            assert row["sources"] == ([0, 2, 2, 5] if case["drops"] else [0, 2, 4, 6])
            at = row["positions"][-1]
            assert row["landed"] == on_target(at, case["targets"][7])
            outcome = "hit" if row["landed"] else "miss"
            assert row["outcome"] == (outcome if row["click"] else "abstain")


def test_timing_archive_and_balanced_order(capsys):
    from openskydive.flow import servo_timing as timing

    cases = servo.experiment()["cases"]
    path = Path(__file__).resolve().parents[1] / "research/flow/servo_timing.json.gz"
    # The old timer stores each pair in implicit guard/local order.
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == (
        "62b9c93202083626c69ed0544254f1b764aefc16aacca456306da06e89917949"
    )
    data = json.loads(gzip.decompress(raw))
    for i in range(6):
        assert sum(timing.order(i, j)[0] == "guard" for j in range(4)) == 2
    timing.report(cases, data)
    assert "2231 / 2304" in capsys.readouterr().out
    data["ns"][0][0][0] = -1
    with pytest.raises(ValueError, match="invalid sample"):
        timing.report(cases, data)


def test_benchmark_rechecks_actions_and_rejects_unpaired_paths():
    from openskydive.flow import servo_timing as timing

    cases = servo.experiment(pairs=1)["cases"]
    data = timing.measure(cases)
    timing.report(cases, data)
    case = cases[0]
    frames = timing.inputs(case)
    case["runs"]["guard"]["click"] = False
    with pytest.raises(ValueError, match="timed path"):
        timing.replay(case, frames, "guard")
    with pytest.raises(ValueError, match="paired timing"):
        timing.inputs(case)
