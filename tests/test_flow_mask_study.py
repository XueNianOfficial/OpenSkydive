"""Fresh command binding, rejected candidates and non-task colour changes."""

import gzip
import json
from dataclasses import replace
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from openskydive.flow import band_stream as base
from openskydive.flow import mask_stream as inputs
from openskydive.flow import mask_study as study
from openskydive.flow import source_scene as scene
from openskydive.flow import source_status_scene as markers

ROOT = Path(__file__).resolve().parents[1] / "research/flow"


@pytest.fixture(scope="module")
def record():
    with gzip.open(ROOT / "mask_study.json.gz") as f:
        return json.load(f)


def test_new_clocks_and_layouts_cover_the_disjoint_design():
    cases = inputs.design()
    known = {c.centers for c in scene.layouts()}
    for design in (markers.design(), base.design()):
        known.update(c.layout.centers for c in design)
    assert len(cases) == len({c.layout.centers for c in cases}) == 64
    for old, new in zip(cases[::2], cases[1::2], strict=True):
        assert old.layout.centers in known
        assert new.layout.centers not in known
        assert new.layout.seed == 190000000 + old.layout.index
        assert old.timing == new.timing == scene.clock(77000 + old.layout.index)
        assert old.effects == new.effects
    assert len(list(inputs.schedule(cases))) == 4608
    measured = list(inputs.schedule(cases, True))
    assert len(measured) == 1024
    assert {c.layout.index for c, _, _, _ in measured} == set(range(8, 16))
    assert {name for _, name, _, _ in measured} == set(markers.SCENES) - {scene.CONTROL}


@pytest.mark.parametrize("index", (0, 1, 6, 7, 13, 14, 15, 20, 21, 22, 27, 28, 35))
def test_disturbances_preserve_full_read_and_change_only_intended_signals(index):
    rgb = scene.render((("A", (31, 42), True), ("B", (112, 62), False)))
    quiet, wash, edge, mixed = (
        inputs.disturb(rgb, index, b) for b in inputs.BACKGROUNDS
    )
    assert quiet is rgb
    assert np.array_equal(wash[:, :, 0] > 220, quiet[:, :, 0] > 220)
    changed = np.nonzero((edge[:, :, 0] > 220) != (quiet[:, :, 0] > 220))
    assert tuple(changed[0]) == (tuple(range(2, 144, 24)) if index % 2 else ())
    assert np.all(changed[1] == 2)
    if index % 28 >= 21:
        assert np.array_equal(mixed[:, :, :2], quiet[:, :, :2])
        assert np.all(mixed[:, :, 2] != quiet[:, :, 2])
    else:
        assert np.array_equal(mixed, [quiet, wash, edge][(index % 28) // 7])
    assert [scene.read(image, "fast") for image in (wash, edge, mixed)] == [
        scene.read(rgb, "fast")
    ] * 3
    with pytest.raises(ValueError):
        inputs.disturb(rgb, index, "blue")


@pytest.mark.parametrize("mode", inputs.MODES)
def test_instrumentation_uses_no_future_labels_and_no_timing_feedback(mode):
    case = inputs.design()[10]
    t = case.timing
    _, samples = base.prepare(t, "impaired", inputs.paint(case, "masked", "mixed"))
    timed = study.process(t.commands, samples, mode, count(0, 53).__next__)
    direct = study.process(t.commands, samples, mode)
    assert timed[:3] == direct[:3] and timed[-1] == [[53, 53]] * len(samples)
    for end in (5, len(samples) // 2, len(samples) - 3):
        commands = tuple(c for c in t.commands if c.at <= samples[end - 1].at)
        prefix = study.process(commands, samples[:end], mode)
        assert prefix[1] == direct[1][:end]
        assert prefix[0]["work"] == direct[0]["work"][:end]
        assert prefix[2] == [(i, p) for i, p in direct[2] if i < end]
    # Target outcomes are never an argument to a reader or the policy.
    alternate = replace(t, restored=tuple(reversed(t.restored)))
    assert study.process(alternate.commands, samples, mode) == direct


@pytest.mark.parametrize("mode", ("bytes", "shape", "stripe", "approved"))
@pytest.mark.parametrize("change", ("still", "swap", "ambiguous"))
def test_previously_disabled_namesake_changes_the_unique_choice_on_return(mode, change):
    # Exploratory control based on the independent review. Both boxes stay
    # fixed, and both status colours have R <= 220. Only the markers change.
    commands = (
        scene.Command(0, "bind", "A"),
        scene.Command(10, "push", "B"),
        scene.Command(42, "pop", None),
    )
    flags = {"still": (True, False), "swap": (False, True), "ambiguous": (True, True)}

    def image(on):
        return scene.render(
            (("A", (40, 50), on[0]), ("A", (140, 50), on[1]), ("B", (180, 80), True))
        )

    before, after = image(flags["still"]), image(flags[change])
    assert np.array_equal(before[:, :, 0] > 220, after[:, :, 0] > 220)
    stream = [
        base.Sample(21, 1, 16, before),
        base.Sample(43, 3, 38, before),
        base.Sample(65, 5, 58, after),
        base.Sample(76, 6, 70, after),
    ]
    _, _, choices, _ = study.process(commands, stream, mode)
    assert all(i != 1 for i, _ in choices)
    post = [(p.source, p.x) for i, p in choices if i >= 2]
    if change == "still" or (change == "ambiguous" and mode == "approved"):
        assert post == [(5, 40), (6, 40)]
    elif change == "swap" and mode != "approved":
        assert post == [(5, 140), (6, 140)]
    else:
        assert post == []


def test_record_conserves_all_cases_and_controls(record):
    rows = record["episodes"]
    assert len(rows) == 4608
    assert study.summarize(rows) == record["summary"]
    assert record["summary"]["exact"] == dict.fromkeys(study.EXACT, True)
    assert any(row["arms"]["approved"]["changes"] for row in rows)
    for label, cell in record["summary"]["groups"].items():
        n = 512 if label.count("/") == 2 else 64
        for arm in cell["arms"].values():
            assert (
                arm["n"] == n == arm["first_right"] + arm["first_wrong"] + arm["none"]
            )
            assert (
                n == arm["sent_right"] + arm["sent_wrong"] + arm["cancel"] + arm["none"]
            )
            assert sum(arm["decisions"].values()) == cell["deliveries"]["read"]
            assert arm["pre_command"] == arm["wrong_binding"] == 0


@pytest.mark.parametrize(
    "patch",
    [
        {"work": "FZ"},
        {"hit_sha256": "0" * 64},
        {"proposal_sha256": "0" * 64},
        {"windows": []},
        {"changes": [[9876543, [], []]]},
    ],
)
def test_trace_mismatch_cannot_be_reported_as_exact(record, patch):
    row = record["episodes"][0]
    arms = dict(row["arms"])
    arms["stripe"] = {**arms["stripe"], **patch}
    with pytest.raises(ValueError):
        study.validate(dict(row, arms=arms))


def test_first_case_rebuilt_and_identity_checks(record):
    spec = next(inputs.schedule(inputs.design()))
    case, name, _link, bg = spec
    row = study.trajectory(*spec, inputs.paint(case, name, bg))
    assert study.encode(row) == study.encode(record["episodes"][0])
    with pytest.raises(ValueError):
        study.summarize([row, row])
    with pytest.raises(ValueError):
        study.summarize([])
    with pytest.raises(ValueError):
        study.validate(dict(row, arms={}))


@pytest.mark.parametrize("index, value", [(0, 1001), (2, "unknown")])
def test_reject_changed_arrival_or_gate_reason_even_if_shared(record, index, value):
    # Keep the same read count and all summary fields for the timestamp case.
    row = record["episodes"][0]
    gate = [list(item) for item in row["gate"]]
    gate[-1][index] = value
    with pytest.raises(ValueError, match="arrival plan|read trace"):
        study.summarize([dict(row, gate=gate)])
