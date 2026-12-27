"""Source order, first decisions and the incomplete-band counterexample."""

import gzip
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from openskydive.flow import band_stream as inputs
from openskydive.flow import band_study as study
from openskydive.flow import source_scene as base
from openskydive.flow import source_status_scene as earlier
from openskydive.flow.source_memory import Hit

PATH = Path(__file__).resolve().parents[1] / "research/flow/band_study.json.gz"


@pytest.fixture(scope="module")
def record():
    with gzip.open(PATH) as f:
        return json.load(f)


def test_fresh_layout_clocks_and_shared_interventions():
    cases = inputs.design()
    previous = {s.centers for s in base.layouts()}
    previous.update(c.layout.centers for c in earlier.design())
    assert len(cases) == len({c.layout.centers for c in cases}) == 64
    for old, new in zip(cases[::2], cases[1::2], strict=True):
        assert old.layout.centers in previous and new.layout.centers not in previous
        assert old.timing == new.timing == base.clock(52000 + old.layout.index)
        assert old.effects == new.effects
        assert all(c.target is None for c in old.timing.commands[4:])
        assert new.layout.seed == 172000000 + old.layout.index


def test_nonsemantic_background_ticks_and_shared_input_are_immutable():
    c = inputs.design()[9]
    plain, ticker, wide = (inputs.paint(c, "masked", b)[1] for b in inputs.BACKGROUNDS)
    assert np.count_nonzero(np.any(ticker != plain, axis=2)) == 24
    assert np.count_nonzero(np.any(wide != plain, axis=2)) == 144
    assert not any(x.flags.writeable for x in (plain, ticker, wide))
    with pytest.raises(ValueError):
        inputs.paint(c, "masked", "unregistered")


def test_high_water_precedes_age_test_ignores_replay_bit_and_slow_reads():
    t = replace(base.clock(0), captures=((0, 1, 5), (2, 1, 5), (4, 1, 5), (40, 1, 5)))
    plan = [
        (5, 0, "slow", False),
        (32, 0, "fast", True),
        (37, 2, "fast", False),
        (38, 1, "fast", False),
        (40, 2, "fast", False),
        (41, 3, "fast", False),
    ]
    assert list(inputs.select(t, plan)) == [
        (32, 0, "read"),
        (37, 2, "expired"),
        (38, 1, "old"),
        (40, 2, "old"),
        (41, 3, "read"),
    ]
    with pytest.raises(ValueError):
        list(inputs.select(t, [(39, 3, "fast", False)]))


def test_identical_pixels_can_supply_a_new_reference_after_return():
    c = inputs.design()[3]
    t = c.timing
    start = t.commands[4].at
    rgb = inputs.paint(c, "steady", "quiet")[0]
    stream = [
        inputs.Sample(start - 1, 8, start - 8, rgb),
        inputs.Sample(start, 9, start - 4, rgb),
        inputs.Sample(start + 8, 11, start + 1, rgb),
    ]
    hits, outputs, updated, _ = study.read_stream(t.commands, stream, "halo")
    assert hits[0] == hits[1] == hits[2]
    assert updated == [63, 0, 0]
    assert not any(i == 1 for i, _ in outputs)
    i, p = outputs[-1]
    assert (i, p.target, p.source, p.start) == (2, t.restored[0], 11, start + 1)


@pytest.mark.parametrize("mode", inputs.MODES)
def test_real_clock_instrumentation_is_passive_and_prefix_safe(mode):
    c = inputs.design()[7]
    rgb = inputs.paint(c, "duplicate", "ticker")
    _, stream = inputs.prepare(c.timing, "impaired", rgb)
    sequence = iter(range(len(stream) * 3))
    recorded = study.read_stream(c.timing.commands, stream, mode, sequence.__next__)
    untimed = study.read_stream(c.timing.commands, stream, mode)
    assert recorded[:3] == untimed[:3] and recorded[-1] == [[1, 1]] * len(stream)
    for cut in (1, len(stream) // 2, len(stream) - 1):
        commands = [c for c in c.timing.commands if c.at <= stream[cut - 1].at]
        part = study.read_stream(commands, stream[:cut], mode)
        assert part[0] == recorded[0][:cut]
        assert part[1] == [(i, p) for i, p in recorded[1] if i < cut]
        assert part[2] == recorded[2][:cut]


def test_invalidation_on_a_cross_boundary_status_change():
    # Top left at y=23 in band 0, stripe at y=39..40 in band 1.
    commands = [base.Command(0, "bind", "A")]
    images = [base.render((("A", (50, 32), state),)) for state in (True, False, True)]
    samples = [
        inputs.Sample(i * 12 + 6, i, i * 12, rgb) for i, rgb in enumerate(images)
    ]
    hit = (Hit("A", 50, 32),)
    for mode in inputs.MODES:
        hits, proposals, _, _ = study.read_stream(commands, samples, mode)
        assert hits == ([hit] * 3 if mode == "core" else [hit, (), hit])
        assert [p.source for _, p in proposals] == (
            [0, 1, 2] if mode == "core" else [0, 2]
        )


def test_record_groups_conserve_every_window_and_visible_read(record):
    rows = record["episodes"]
    assert len(rows) == 3456
    assert study.summarize(rows) == record["summary"]
    assert record["summary"]["exact"] == {"frame": True, "halo": True}
    assert any(row["arms"]["core"]["wrong_reads"] for row in rows)
    for key, item in record["summary"]["groups"].items():
        for mode, counts in item["arms"].items():
            n = 512 if key.count("/") == 2 else 64
            assert (
                n
                == counts["n"]
                == counts["first_right"] + counts["first_wrong"] + counts["none"]
            )
            assert (
                n
                == counts["sent_right"]
                + counts["sent_wrong"]
                + counts["cancel"]
                + counts["none"]
            )
            assert not counts["pre_command"] and not counts["wrong_binding"]
            assert counts["bands_refreshed"] <= 6 * item["delivery"]["read"]
            if mode != "core":
                assert (
                    not counts["changed_windows"]
                    and not counts["changed_streams"]
                    and not counts["changed_reads"]
                )


def test_rebuild_one_episode_and_fail_closed_on_bad_masks(record):
    row = record["episodes"][0]
    case = inputs.design()[0]
    name, background, link = row["scene"], row["background"], row["link"]
    regenerated = study.trajectory(
        case, name, link, background, inputs.paint(case, name, background)
    )
    assert study.encode(row) == study.encode(regenerated)
    with pytest.raises(ValueError):
        study.summarize([row, row])
    with pytest.raises(ValueError):
        study.summarize([dict(row, arms={})])
    arms = {**row["arms"], "halo": {**row["arms"]["halo"], "updated": "ff"}}
    with pytest.raises(ValueError):
        study.summarize([dict(row, arms=arms)])


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"updated": "00"}, "refresh"),
        ({"wrong_reads": [[0, [], []]]}, "hit"),
        ({"hit_sha256": "0" * 64}, "hit"),
        ({"proposal_sha256": "0" * 64}, "proposal"),
        ({"changed_windows": [0]}, "return"),
        ({"windows": []}, "return"),
    ],
)
def test_inconsistent_differences_cannot_appear_as_parity(record, patch, message):
    row = record["episodes"][0]
    arms = dict(row["arms"])
    arms["halo"] = {**arms["halo"], **patch}
    with pytest.raises(ValueError, match=message):
        study.validate_row(dict(row, arms=arms))


def test_missing_trajectory_or_false_source_type_fails(record):
    row = record["episodes"][0]
    with pytest.raises(ValueError, match="missing trajectory"):
        study.summarize([row])
    with pytest.raises(ValueError, match="unknown"):
        study.summarize([dict(row, index=False)])
    with pytest.raises(ValueError, match="source admission"):
        study.validate_row(dict(row, gate=row["gate"][:1] * 2))


@pytest.mark.parametrize(
    ("packet", "field", "value"),
    [(-1, 0, -999), (0, 0, 11), (0, 1, False)],
)
def test_frozen_arrivals_cannot_be_changed_even_if_read_count_matches(
    record, packet, field, value
):
    row = record["episodes"][0]
    gate = [list(item) for item in row["gate"]]
    gate[packet][field] = value
    with pytest.raises(ValueError, match="arrival plan"):
        study.summarize([dict(row, gate=gate)])


def test_rejected_delivery_is_also_bound_to_the_plan(record):
    row = next(
        r for r in record["episodes"] if any(flag == "old" for _, _, flag in r["gate"])
    )
    gate = [list(item) for item in row["gate"]]
    next(item for item in gate if item[2] == "old")[2] = "expired"
    with pytest.raises(ValueError, match="arrival plan"):
        study.summarize([dict(row, gate=gate)])
