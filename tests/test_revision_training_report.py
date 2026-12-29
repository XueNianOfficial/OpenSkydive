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


def test_clock_checkout_line_endings_and_tampering(tmp_path):
    source = report.ROOT / "clock_train"
    for name in report.CLOCK:
        data = (source / name).read_bytes()
        (tmp_path / name).write_bytes(data.replace(b"\r\n", b"\n") if name.endswith(".json") else data)
    assert report.clock(tmp_path) == report.clock(source)
    for name in report.CLOCK:
        if not name.endswith(".json"):
            continue
        path = tmp_path / name
        original = path.read_bytes()
        path.write_bytes(original.replace(b"\n", b"\r\n"))
        report.clock(tmp_path)
        for corrupt in (original.replace(b"\n", b"\r\n", 1), original+b" ", original.replace(b"\n", b"\r")):
            path.write_bytes(corrupt)
            with pytest.raises(ValueError, match=name):
                report.clock(tmp_path)
        path.write_bytes(original)


def test_permit_does_not_accept_crlf_rewrite(tmp_path):
    name = "hard-dev.json"
    data = (report.ROOT / "permit_train" / name).read_bytes()
    (tmp_path / name).write_bytes(data.replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match=name):
        report.evidence(tmp_path, {name:report.PERMIT[name]})
