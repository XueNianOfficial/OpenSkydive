"""Controls for the synthetic relative-time likelihood and paired scorer."""

import json
from math import exp, prod, sqrt
from pathlib import Path

import pytest

from openskydive.flow import renewal_calibration as cal
from openskydive.flow.renewal import RATES, Frame, RateProbe

ON = (1, 0, 1, 1)
OFF = (0, 1, 0, 0)


def test_single_transition_matches_independent_markov_product():
    probe = RateProbe()
    probe.observe(Frame(1000, 4000, ON))
    probe.observe(Frame(8000, 11000, (1, 1, 0, 1)))
    weights = []
    for rate in RATES:
        stay = exp(-7000 * rate)
        refresh = 1 - stay
        weights.append(
            prod([(stay + refresh * 0.72) ** 2, refresh * 0.72, refresh * 0.28])
        )
    assert probe.distribution() == pytest.approx([v / sum(weights) for v in weights])
    expected = sum(
        w * 0.28 * (1 - exp(-r * 11000)) for w, r in zip(weights, RATES, strict=True)
    ) / sum(weights)
    assert probe.disappearance(0, 11000) == pytest.approx(expected)


def test_only_source_differences_matter():
    def estimate(gap, shift):
        frames = []
        for i in range(6):
            t = shift + i * gap
            frames.append(Frame(t, t + 200, ON if i % 2 else OFF))
        _, actual, fixed = cal.forecast(frames, 0, frames[-1].delivered)
        return actual, fixed

    short, a = estimate(7000, 0)
    long, b = estimate(31000, 0)
    assert short > long and a == b
    assert estimate(7000, 719357) == (short, a)


def test_repeated_and_old_sources_do_not_change_posterior():
    probe = RateProbe()
    assert probe.disappearance(0, 0) is None
    assert probe.observe(Frame(9, 10, ON))
    assert probe.observe(Frame(22, 30, OFF))
    before = probe.distribution()
    assert not probe.observe(Frame(22, 31, ON))
    assert not probe.observe(Frame(20, 32, ON))
    assert probe.distribution() == before
    assert probe.disappearance(0, 32) is None
    with pytest.raises(ValueError):
        probe.disappearance(1, 31)
    with pytest.raises(ValueError):
        probe.observe(Frame(23, 31, ON))


def test_history_is_anchored_to_newest_source():
    probe = RateProbe()
    probe.observe(Frame(0, 0, OFF))
    probe.observe(Frame(250000, 270000, ON))
    assert probe.distribution() != cal.PRIOR
    probe.observe(Frame(250001, 270001, ON))
    control = RateProbe()
    control.observe(Frame(250000, 270000, ON))
    control.observe(Frame(250001, 270001, ON))
    assert probe.distribution() == control.distribution()


@pytest.mark.parametrize(
    "bad",
    [
        Frame(3, 2, ON),
        Frame(True, 2, ON),
        Frame(1, 2, (1, 1, 2, 0)),
        Frame(1, 2, (0,)),
    ],
)
def test_reject_bad_observations(bad):
    with pytest.raises(ValueError):
        RateProbe().observe(bad)


def test_no_access_to_unseen_suffix_or_scoring_rate():
    frames = [Frame(1, 4, OFF), Frame(45000, 47000, ON)]
    prefix = cal.forecast(frames, 0)
    for bits in (ON, OFF):
        suffix = [Frame(cal.AT - 1, cal.AT + 1, bits)]
        assert cal.forecast(frames + suffix, 0) == prefix
    a = cal.score(0, 12000, lambda _: ON, frames, 0)
    b = cal.score(0, 192000, lambda _: OFF, frames, 0)
    assert a[:5] == b[:5] and a.truth != b.truth and a.absent != b.absent


def test_six_observation_control_pairs_draws_and_outcomes():
    rows = [(k, r) for k, r in cal.trials(3) if k[0] == "six" and r]
    assert rows
    for (mode, mean, gap, delay), r in rows:
        same = [s for (_, m, _, _), s in rows if m == mean and s.seed == r.seed]
        assert len(same) == 3
        assert all(
            s.age == 48000 and s.absent == r.absent and s.truth == r.truth for s in same
        )
        assert len(cal.six_sources(r.seed, gap)) == 6


def test_standard_error_accounts_for_repeated_clocks_and_empty_seed():
    a = cal.Trial(0, 10, 1, 0, 0, 0, 0)
    b = cal.Trial(1, 10, 0, 1, 0, 0, 0)
    delta, width = cal.difference([a, a, b], 3, "absent")
    assert delta == pytest.approx(1 / 3)
    assert width == pytest.approx(1.96 * sqrt(3) * 4 / 9)
    assert cal.difference([a, a, b] * 5, 3, "absent") == (delta, width)


def test_age_subset_excludes_exactly_30ms_and_other_modes(monkeypatch):
    def cases(n):
        for mode, size in (("full", 18), ("missing", 18), ("six", 9)):
            for i in range(size):
                for seed, age in enumerate((30000, 30001)):
                    yield (mode, i, 0, 0), cal.Trial(seed, age, 0, 0, 0, 0, seed)

    monkeypatch.setattr(cal, "trials", cases)
    groups = cal.report(2)["groups"]
    assert groups["full"]["visible"] == 36
    assert groups["full_over_30ms"]["visible"] == 18
    assert groups["full_over_30ms"]["absent"] == 18


def test_published_group_counts_include_all_visible_trials():
    path = (
        Path(__file__).resolve().parents[1] / "research/flow/renewal_calibration.json"
    )
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["seeds"] == cal.N
    assert len(data["cells"]) == 45
    for mode, size in (("full", 18), ("missing", 18), ("six", 9)):
        cells = [c for c in data["cells"] if c["mode"] == mode]
        assert len(cells) == size
        for key in ("visible", "absent"):
            assert sum(c[key] for c in cells) == data["groups"][mode][key]
