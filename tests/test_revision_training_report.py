"""The public training summaries must stay usable without torch or raw logs."""
from pathlib import Path

import pytest

from openskydive.revision_memory import training_report as report


def test_public_training_tables():
    permit = report.permit(report.ROOT / "permit_train")
    assert (permit["negative"], permit["nonnegative"], permit["clean_negative"]) == (40,152,192)
    assert permit["all_ties_outside_lamp"] == 8
    assert permit["development"]["smooth"]["locked"]["mean"] == 128
    assert permit["development"]["hard"]["locked"]["mean"] == 64
    t1 = report.clock(report.ROOT / "clock_train")
    assert t1["double"]["learned"] == 105
    assert t1["double"]["nearest"] == 98
    assert t1["offset_ms"] == 32


def test_reject_changed_table(tmp_path: Path):
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="summary.json"):
        report.evidence(tmp_path, {"summary.json":report.CLOCK["summary.json"]})
