"""Clock, causality and abstention controls for the synthetic final epoch check."""

from collections import Counter

import pytest

from openskydive.flow import predispatch_epoch as epoch


@pytest.fixture(scope="module")
def sweep():
    return epoch.replay()


def test_clock_breakpoints_and_no_change_to_other_scenes(sweep):
    baseline, runs = sweep
    assert len(baseline) == 160
    assert sum(len(r["outcomes"]) for r in baseline.values()) == 15360
    assert tuple(runs) == (0, 1, 2, 3, 4, 7, 8, 16)
    expected = (0, 0, 96, 96, 192, 192, 288, 288)
    for groups, stale in zip(runs.values(), expected, strict=True):
        assert groups.keys() == baseline.keys()
        assert epoch.counts(groups, "switch") == Counter(S=stale, R=1536 - stale)
        assert epoch.counts(groups, "hidden") == {"M": 1478, "V": 58}
        assert epoch.counts(groups, "stable") == {"H": 1478, "V": 58}
        for key, codes in groups.items():
            old = baseline[key]["outcomes"]
            if key.startswith("switch/"):
                assert all(
                    a == b or (a, b) == ("S", "R")
                    for a, b in zip(old, codes, strict=True)
                )
            else:
                assert codes == old


def test_all_stale_tickets_have_the_predicted_irreversible_window(sweep):
    baseline, runs = sweep
    vulnerable = [r for r in baseline.values() if "S" in r["outcomes"]]
    assert len(vulnerable) == 3
    assert all(r["outcomes"] == "S" * 96 for r in vulnerable)
    assert sorted(r["clock"][1:] for r in vulnerable) == [
        [162000, 164000],
        [162000, 166000],
        [162000, 170000],
    ]
    for delay, groups in runs.items():
        for key, row in baseline.items():
            if "S" in row["outcomes"]:
                expected = "R" if 163000 + delay * 1000 <= row["clock"][2] else "S"
                assert groups[key] == expected * 96


@pytest.mark.parametrize("due", [164000, 166000, 170000])
def test_inclusive_tie_and_feasible_delay_decompositions(due):
    # Sweep one microsecond on both sides of the exact cancellation boundary.
    boundary = due - 163000
    for delay in (boundary - 1, boundary, boundary + 1):
        for tail in (0, delay // 2, delay):
            decision = epoch.recheck(
                "dispatch",
                162000,
                due,
                163000,
                notify_us=delay - tail,
                terminal_us=tail,
            )
            assert decision == ("revision" if delay <= boundary else "dispatch")


@pytest.mark.parametrize("prior", ["revision", "visual", "unconfirmed"])
def test_recheck_cannot_revive_or_relabel_prior_rejections(prior):
    for revision in (None, 159000, 163000):
        assert epoch.recheck(prior, 162000, 164000, revision, notify_us=0) == prior


def test_delay_inputs_and_unreachable_check():
    for bad in (-1, True, 1.5, None):
        with pytest.raises(ValueError):
            epoch.recheck("dispatch", 162000, 164000, None, notify_us=bad)
    with pytest.raises(ValueError, match="precede"):
        epoch.recheck("dispatch", 162000, 164000, None, notify_us=0, terminal_us=2001)
    with pytest.raises(ValueError, match="superseded"):
        epoch.recheck("dispatch", 162000, 164000, 162000, notify_us=10000)
    with pytest.raises(ValueError, match="unknown"):
        epoch.recheck("S", 162000, 164000, None, notify_us=0)
    assert epoch.recheck("dispatch", 162000, 164000, None, notify_us=0) == "dispatch"
    assert epoch.recheck("dispatch", 162000, 164000, 164001, notify_us=0) == "dispatch"


def test_reject_modified_baseline(monkeypatch, tmp_path):
    path = tmp_path / "modified.gz"
    path.write_bytes(epoch.ARCHIVE.read_bytes() + b" ")
    monkeypatch.setattr(epoch, "ARCHIVE", path)
    with pytest.raises(ValueError, match="archive"):
        epoch.replay()
