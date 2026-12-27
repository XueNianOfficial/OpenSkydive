"""Check original denominators and causality in the navigation decomposition."""

import gzip
import json
from copy import deepcopy

import pytest

from openskydive.capture_study import verification as v
from openskydive.capture_study.navigation_replay import bundle, query
from openskydive.paired.evidence import digest, load


def test_verification_subtotals():
    result = v.analyze()
    assert digest(v.REPORT) == v.REPORT_SHA and v.typed_equal(result, load(v.REPORT))
    for arm, issue, opened, skip in (
        ("A", 41, 26, 36),
        ("H", 49, 32, 0),
        ("L", 0, 0, 112),
    ):
        groups = result["arms"][arm]
        detail = result["details"][arm]
        assert groups["switched"]["n"] == groups["displaced"]["n"] == 12
        assert groups["switched"]["page_first_count"] == 2
        assert groups["displaced"]["page_first_count"] == 6
        assert (
            detail["revision"]["to_issue"]["under_30_ms"]
            == {"A": 1, "H": 5, "L": 0}[arm]
        )
        post = detail["post_action"]["all"]
        assert post["n"] == post["in_flight"] == post["first_rgb_matches_used"] == 346
        assert post["first_missing_in_readings"] == skip
        misses = detail["post_action"]["skipped"]
        assert misses["first_missing_in_readings"] == misses["n"] == skip
        assert misses["prior_encoding_at_first_return"] == skip
        assert misses["prior_forward_at_first_return"] == (skip - 1 if skip else 0)
        assert groups["page_first"]["n"] == 82
        assert groups["direct"]["n"] == 182
        g = groups["all"]
        assert g["n"] == 264 and g["rereads"] == 24
        assert g["stages"]["query_to_issue"]["under_30_ms"] == issue
        assert g["stages"]["query_to_open"]["under_30_ms"] == opened
        assert g["stages"]["query_to_accept"]["under_30_ms"] == 0
        assert g["minimum_residual_ns"] > 30_000_000
        assert g["stages"]["query_to_sent"]["under_30_ms"] == 0
        assert (
            g["skipped_after_sent"].get("1", 0)
            + g["skipped_after_page_sent"].get("1", 0)
            == skip
        )
        assert (
            g["skipped_after_sent"]["0"] + g["skipped_after_page_sent"]["0"]
            == 346 - skip
        )
    for example in result["examples_H"].values():
        assert sum(example["whole"].values()) == example["stages"]["query_to_accept"]
        assert sum(example["open"].values()) == example["stages"]["open_to_accept"]
        assert sum(example["initial"].values()) == example["stages"]["query_to_issue"]


def test_exact_stamps_and_order():
    assert v.intervals(["a", "b"], [1, 1, 3]) == {"a": 0, "b": 2}
    for times in ([0, 2, 1], [0, 2], [-1, 0, 1], [False, 1, 2]):
        with pytest.raises(ValueError, match="overlap"):
            v.intervals(["a", "b"], times)
    with pytest.raises(ValueError):
        v.intervals(["a", "a"], [0, 1, 2])


@pytest.fixture(scope="module")
def session():
    with gzip.open(v.reader_study.ARCHIVE / "rclass02.jsonl.gz", "rb") as stream:
        next(stream)
        return json.loads(next(stream))


def test_replay_frames_and_clocks(session):
    for value in v.decompose(session):
        item = query(session, value)
        assert item["frames"][0]["seq"] == value["initial_seq"]
        assert item["frames"][-1]["seq"] == value["verified_seq"]
        assert len(item["commands"]) == 1 + int(value["switched"])
        assert (item["revision"] is not None) == value["switched"]
        for f in item["frames"]:
            assert f["rgb"] == session["captures"][f["seq"] - 1]["rgb"]
            assert ("effect" in f) == (f["role"] == "used")
            if f["role"] == "previous":
                assert f["start"] < f["sent"] < f["end"]


def test_replay_package_is_exclusive_and_bound(tmp_path):
    folder = tmp_path / "replay"
    members = {"index.html": b"mock", "images/test.png": b"mock-image"}
    first = bundle(folder, members, create=True)
    assert first["files"] == 2 and first == bundle(folder, members)
    with pytest.raises(FileExistsError):
        bundle(folder, members, create=True)
    with pytest.raises(ValueError):
        bundle(folder, {"index.html": b"mock"})
    (folder / "images/test.png").write_bytes(b"broken")
    with pytest.raises(ValueError):
        bundle(folder, members)


@pytest.mark.parametrize(
    "tamper",
    [
        "sent",
        "aliased",
        "generation",
        "older",
        "failed",
        "wrong_effect",
        "min_seq",
        "reversed",
        "unseen",
        "read_twice",
        "closing",
        "stale_signal",
        "invalid_revision",
        "older_version",
        "mixed_rereads",
        "duplicate_prediction",
    ],
)
def test_wrong_chain_fails(session, tamper):
    r = deepcopy(session)
    q = r["queries"][0]
    act = r["actions"][q["action_end"] - 1]
    c = act["checks"][0]
    read = next(x for x in r["reads"] if x["seq"] == c["seq"])
    pred = next(x for x in r["readings"] if x["seq"] == c["seq"])
    if tamper == "sent":
        act["sent"] += 0.000001
    elif tamper == "aliased":
        read["source"] -= 1
    elif tamper == "generation":
        read["generation"] -= 1
    elif tamper == "older":
        read["boundary"] = r["captures"][read["source"] - 1]["start"] + 0.000001
    elif tamper == "failed":
        c["verdict"] = "retry"
    elif tamper == "wrong_effect":
        c["raw"][0] = 0
    elif tamper == "min_seq":
        read["min_seq"] -= 1
    elif tamper == "reversed":
        pred["published_at"] = pred["end"] - 0.000001
    elif tamper == "unseen":
        c["seq"] = len(r["captures"]) + 1
    elif tamper == "closing":
        pred["signal_closing"] = True
    elif tamper == "stale_signal":
        pred["signal_generation"] -= 1
    elif tamper in ("invalid_revision", "older_version"):
        switched = next(t for t in r["queries"] if t["command"] != t["first_command"])
        if tamper == "invalid_revision":
            r["requests"][switched["version"] - 1]["submitted_at"] = switched["start"]
        else:
            r["commands"][switched["command"]]["version"] -= 1
    elif tamper == "mixed_rereads":
        next(t for t in r["queries"] if t["displaced"])["displaced"] = False
    elif tamper == "duplicate_prediction":
        r["readings"].append(pred)
        r["timings"]["cpu_reader"].append(r["timings"]["cpu_reader"][-1])
    else:
        r["reads"].append(read)
    with pytest.raises(ValueError):
        list(v.decompose(r))
