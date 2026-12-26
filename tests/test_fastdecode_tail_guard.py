"""Regression checks for the two pre-instrumentation releases and new gates."""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest

from openskydive.fastdecode.live import release_tail, verify_final_checks, verify_live


@pytest.fixture(scope="module")
def legacy():
    path = (
        Path(__file__).resolve().parents[1] / "research/paired/prefixheldout01.jsonl.gz"
    )
    with gzip.open(path, "rt", encoding="utf-8") as archive:
        meta = json.loads(next(archive))
        row = next(
            r for r in map(json.loads, archive) if r["run"] == "r02-c107-header_buffer"
        )
    return meta, row


@pytest.mark.parametrize("at", [101.31, 112.0])
def test_filling_in_unpublished_goal_cannot_clear_old_uncertainty(legacy, at):
    meta, row = deepcopy(legacy)
    trace = row["decoding"][0]
    assert release_tail(row, trace)["evidence"] == "gate_unobserved"
    trace["published"].append([at, "C"])
    with pytest.raises(ValueError, match="unverified partial"):
        verify_live(row)
    trace["start"] += 0.001
    with pytest.raises(ValueError, match="unverified partial"):
        verify_final_checks(meta, [row])


def test_new_recording_may_reuse_trial_label(legacy):
    _, row = deepcopy(legacy)
    q = row["decoding"][0]
    q["start"] += 0.001
    q["published"].append([101.31, "C"])
    q["final_checks"] = [[100.72, 100.73, False]] + [
        [at - 0.006, at - 0.001, False] for at, _ in q["published"]
    ]
    verify_live(row)
    q["published"][1][1] = "FE"
    q["published"].pop(2)
    q["final_checks"].pop(3)
    with pytest.raises(ValueError, match="invalid publication"):
        verify_live(row)


def test_language_end_bounds_publication_even_before_request_end(legacy):
    _, row = deepcopy(legacy)
    q = row["decoding"][0]
    q["start"] += 0.001
    q["published"].append([112, "C"])
    with pytest.raises(ValueError, match="language interval"):
        verify_live(row)


def test_removing_both_manifest_and_trace_checks_cannot_downgrade_recorder():
    meta = {"manifest": {"suite": "speed-pilot", "sources": {}}, "warmup_trials": []}
    with pytest.raises(ValueError, match="unrecognized recorder"):
        verify_final_checks(meta, [{"decoding": [{}]}])


def test_delimited_prefix_cannot_be_reassigned_to_post_eos_checks(legacy):
    _, row = deepcopy(legacy)
    q = row["decoding"][0]
    q["start"] += 0.001
    q["prefixes"] = [[100.60, q["raw"]]]
    q["published"].append([101.31, "C"])
    q["final_checks"] = [[100.72, 100.73, False]] + [
        [at - 0.006, at - 0.001, False] for at, _ in q["published"]
    ]
    with pytest.raises(ValueError, match="prefix publication after EOS"):
        release_tail(row, q)
