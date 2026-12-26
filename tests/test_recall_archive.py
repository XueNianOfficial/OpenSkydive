"""Compressed paired journal audits use CPU doubles and a local public receipt fixture."""

import asyncio
import gzip
import hashlib
import json
from pathlib import Path

import pytest
import torch

from openskydive.recall import Policy, paired_archive, receipt_probe


def design(suite):
    return [
        {
            "round": r,
            "case": c,
            "mode": m,
            "run": f"r{r:02d}-c{c:03d}-{m}",
            "seed": c,
            "flipped": bool(c % 2),
            "task": {"prompt": "private fixture"},
        }
        for r in range(1, 5)
        for c in paired_archive.CASES[suite]
        for m in paired_archive.MODES
    ]


@pytest.fixture
def fixture(monkeypatch):
    path = (
        Path(__file__).resolve().parents[1]
        / "research"
        / "recall"
        / "receipt-eight.json"
    )
    trials = json.loads(path.read_text(encoding="utf8"))["trials"]
    trace = next(t["trace"] for t in trials if t["condition"] == "clean")
    trace["received"] = [
        {"event": "save", "outcome": "applied", "window": trace["actions"][0]["goal"]}
    ]
    monkeypatch.setattr(
        receipt_probe,
        "load_policy",
        lambda: (Policy("frame").eval(), lambda scores: torch.tensor([0.0, 1.0])),
    )
    order = design("heldout")
    header = {
        "format": "openskydive.paired.v1",
        "manifest": {"suite": "heldout", "order": order},
        "warmup_trials": [trace],
    }
    other = {
        "actions": [{"kind": "open"}],
        "received": [{"event": "A"}],
        "requests": [{}],
        "readings": [{}],
        "reads": [{}],
        "captures": [{}],
        "receipts": [],
        "boundaries": [{}, {}],
    }
    rows = [{**(other if i else trace), **item} for i, item in enumerate(order)]
    return header, rows


def write_archive(tmp_path, header, rows):
    path = tmp_path / "input.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf8") as stream:
        stream.write(json.dumps(header) + "\n")
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return path


def test_stream_matches_folder_auditor(tmp_path, fixture):
    header, rows = fixture
    archive = write_archive(tmp_path, header, rows)
    result = asyncio.run(paired_archive.audit_archive(archive))
    assert result.pop("suite") == "heldout"
    assert (
        result.pop("archive_sha256") == hashlib.sha256(archive.read_bytes()).hexdigest()
    )
    assert result["files"] == 192
    assert result["outcomes"] == {"applied_written": 1}
    assert result["duplicates_blocked"] == 1
    assert "private fixture" not in json.dumps(result)
    # The original directory CLI shares the same verifier and counters.
    for row in rows:
        (tmp_path / (row["run"] + ".json")).write_text(json.dumps(row), encoding="utf8")
    assert asyncio.run(receipt_probe.audit(tmp_path)) == result


@pytest.mark.parametrize("suite", ["fixed", "heldout"])
def test_manifest_rejects_missing_or_duplicate_runs(suite):
    order = design(suite)
    header = {
        "format": "openskydive.paired.v1",
        "manifest": {"suite": suite, "order": order},
    }
    assert paired_archive._order(header) == (suite, order)
    order.pop()
    with pytest.raises(ValueError, match="incomplete"):
        paired_archive._order(header)
    order.append(order[0])
    with pytest.raises(ValueError, match="duplicate"):
        paired_archive._order(header)


@pytest.mark.parametrize(
    "fault",
    [
        "unknown_format",
        "other_suite",
        "missing",
        "extra",
        "reordered",
        "seed",
        "bad_receipts",
        "missing_checks",
        "missing_draft",
        "missing_comparison",
        "missing_mismatch",
        "missing_source",
        "missing_requests",
        "wrong_event",
        "gzip",
    ],
)
def test_bad_archive_does_not_yield_a_report(tmp_path, fixture, fault):
    header, rows = fixture
    first = rows[0]
    match fault:
        case "unknown_format":
            header["format"] = "legacy"
        case "other_suite":
            header["manifest"]["suite"] = "pilot"
        case "missing":
            rows.pop()
        case "extra":
            rows.append(rows[-1])
        case "reordered":
            rows[1], rows[2] = rows[2], rows[1]
        case "seed":
            first["seed"] += 5
        case "bad_receipts":
            first["received"].clear()
        case "missing_checks":
            del first["actions"][0]["checks"]
        case "missing_draft":
            del first["actions"][0]["draft_seq"]
        case "missing_comparison":
            first["receipts"].clear()
        case "missing_mismatch":
            del first["actions"][0]["checks"][-1]["mismatch"]
        case "missing_source":
            del first["reads"][-2]["source"]
        case "missing_requests":
            del first["requests"]
        case "wrong_event":
            first["received"][0]["event"] = "A"
        case "gzip":
            pass
        case _:
            raise AssertionError(fault)
    archive = write_archive(tmp_path, header, rows)
    if fault == "gzip":
        archive.write_bytes(archive.read_bytes()[:-6])
    with pytest.raises((EOFError, ValueError)):
        asyncio.run(paired_archive.audit_archive(archive))


def test_duplicate_keys_and_non_object_lines_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        paired_archive._decode('{"run":1,"run":2}')
    with pytest.raises(TypeError):
        paired_archive._decode("[]")
