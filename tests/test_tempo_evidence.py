"""Checks on the exported public tables. No raw traces, labels from disk models or GPU needed."""
import numpy as np
import pytest

from tools import tempo_evidence as ev


def test_public_language_and_group_completeness():
    truths = ev._check_language(ev.OUT)
    table = ev._tables(ev.OUT, truths)
    assert len(truths) == 144
    assert sum(m[...,0].sum() for m in table.values()) == 749952
    assert len(table) == 38


def test_main_comparison_and_sensitivity():
    ev.verify(ev.OUT)


def test_swapping_prior_mass_leaves_independent_data_unchanged():
    values = np.zeros((3, 3, 2, len(ev.RAW)+1), dtype=int)
    values[..., 0] = 8
    values[..., 1] = 3
    table = {("B", "probe", "revision"): values}
    for regime in ev.WEIGHTS:
        np.testing.assert_array_equal(ev._metrics(table, "B", "probe", regime)["R"], [3/8]*3)
    values[:,2,1,1] += 3
    a,b,c = [ev._metrics(table, "B", "probe", x)["R"][0] for x in ev.WEIGHTS]
    assert a > b > c


def test_corruption_fails_before_recomputing(tmp_path):
    (tmp_path/"manifest.json").write_bytes((ev.OUT/"manifest.json").read_bytes())
    (tmp_path/"calls.csv").write_text("wrong", encoding="utf8")
    with pytest.raises(ValueError, match="contents changed"):
        ev.verify(tmp_path)
