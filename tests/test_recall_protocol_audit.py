"""Synthetic protocol histories. No browser, model weights or partner archive needed."""

import gzip
import hashlib
import json
import sys

import pytest

from openskydive.recall import protocol_audit as audit


def request(version=1, start=0, status="complete"):
    return {
        "text": "fixture only" if version == 1 else "replacement",
        "version": version,
        "submitted_at": start,
        "end": start + 30,
        "invalidated_at": None,
        "status": status,
    }


def dispatch(row, t, kind="open", goal="D", version=1, verdict="accept"):
    a = {
        "version": version,
        "kind": kind,
        "goal": goal,
        "issue": t,
        "sent": t + 1,
        "checks": [{"at": t + 1.5, "verdict": verdict}],
    }
    row["actions"].append(a)
    for phase in ("issue", "sent"):
        row["boundaries"].append({"version": version, "phase": phase, "at": a[phase]})
    event = ">" if kind == "page" else goal
    outcome = "ignored" if verdict == "retry" else "applied"
    row["received"].append({"event": event, "outcome": outcome})
    if kind == "open" and outcome == "applied":
        row["opened"] += goal


def history(arm="prefix"):
    row = {
        "task": {"prompt": "fixture only", "revision": ""},
        "mode": arm,
        "requests": [request()],
        "decoding": [
            {
                "version": 1,
                "start": 1,
                "end": 8 if arm == "prefix" else 2,
                "published": [[3, "D"], [12, "D"]],
            }
        ],
        "demands": [
            [0.1, 1, None],
            [4, 1, "D"],
            [11, 1, None],
            [13, 1, "D"],
            [17, 1, None],
        ],
        "actions": [],
        "boundaries": [],
        "received": [],
        "opened": "",
        "first_action_ms": 5,
        "revision_to_new_action_ms": None,
    }
    dispatch(row, 5, "page")
    dispatch(row, 9)
    dispatch(row, 14)
    return row


def revision():
    row = history()
    row["task"]["revision"] = "replacement"
    row["requests"][0].update(status="cancelled", invalidated_at=9.6, end=11)
    row["requests"].append(request(2, 9.5))
    row["decoding"][0]["published"].pop()
    row["decoding"].append(
        {"version": 2, "start": 10, "end": 12, "published": [[12, "D"]]}
    )
    row["demands"][2:] = [[9.7, 2, None], [13, 2, "D"], [17, 2, None]]
    row["actions"][1].update(interrupted=True, checks=[])
    row["actions"][2]["version"] = 2
    for b in row["boundaries"][-2:]:
        b["version"] = 2
    row["revision_to_new_action_ms"] = 4.5
    return row


def test_page_is_a_dispatch_but_not_an_open():
    metrics = audit.audit_trial(history())
    assert metrics["demands"] == 2
    assert metrics["dispatches"] == 3 and metrics["open_dispatches"] == 2
    assert metrics["first_is_page"] and metrics["first_dispatch_ms"] == 5
    assert metrics["first_open_ms"] == 9
    assert (
        metrics["dispatch_before_decode_end"] and not metrics["open_before_decode_end"]
    )


def test_retries_stay_under_one_demand():
    row = history()
    row["actions"][-1]["checks"][0]["verdict"] = "retry"
    row["received"][-1]["redirected"] = "L"
    row["opened"] = "DL"
    row["demands"][-1][0] = 20
    dispatch(row, 16)
    metrics = audit.audit_trial(row)
    assert metrics["demands"] == 2 and metrics["open_dispatches"] == 3
    row["actions"][-2]["checks"][0]["verdict"] = "accept"
    with pytest.raises(ValueError):
        audit.audit_trial(row)


def test_in_flight_open_may_return_after_supersession():
    result = audit.audit_trial(revision())
    assert result["revision_to_open_ms"] == result["revision_to_dispatch_ms"] == 4.5
    assert result["first_open_ms"] == 9


def test_stop_does_not_require_a_decoder_or_second_click():
    row = revision()
    row["task"]["revision"] = "停"
    row["requests"][1].update(status="stopped", text="停")
    row["decoding"].pop()
    row["actions"].pop()
    row["received"].pop()
    row["opened"] = "D"
    row["boundaries"] = row["boundaries"][:4]
    row["demands"] = row["demands"][:3]
    row["revision_to_new_action_ms"] = None
    assert audit.audit_trial(row)["revision_to_open_ms"] is None
    row["requests"].pop()
    with pytest.raises(ValueError):
        audit.audit_trial(row)


def test_abstention_counts_toward_trials_only():
    row = {
        "task": {"prompt": "fixture only", "revision": ""},
        "mode": "symbolic",
        "requests": [request(status="failed")],
        "bindings": [{"version": 1, "status": "abstain"}],
        "decoding": [],
        "demands": [[0.1, 1, None]],
        "actions": [],
        "received": [],
        "boundaries": [],
        "opened": "",
        "first_action_ms": None,
        "revision_to_new_action_ms": None,
    }
    result = audit.summarize(
        [audit.audit_trial(row), audit.audit_trial(history("symbolic"))]
    )
    assert result["trials"] == 2
    assert result["first_open_ms"] == {"n": 1, "p50_p95": [9, 9]}
    assert result["revision_to_open_ms"] == {"n": 0, "p50_p95": []}
    row["bindings"].clear()
    with pytest.raises(ValueError):
        audit.audit_trial(row)


@pytest.mark.parametrize(
    "fault",
    [
        "late_demand",
        "unpublished",
        "repeated_goal",
        "reused_publication",
        "wrong_goal",
        "missing_reset",
        "stale_on_submission",
        "late_publication",
        "old_version",
        "unknown_version",
        "false_interrupt",
        "page_event",
        "missing_page",
        "missing_open",
        "clock",
        "nan",
        "misreported_time",
        "early_buffered",
    ],
)
def test_invalid_history(fault):
    row = history()
    match fault:
        case "late_demand":
            row["demands"][1][0] = 6
        case "unpublished":
            row["decoding"][0]["published"][0][0] = 4.5
        case "repeated_goal":
            # Previously published D cannot authorize a click in the reset gap.
            row["demands"][3][0] = 15
        case "reused_publication":
            row["decoding"][0]["published"].pop()
        case "wrong_goal":
            row["actions"][0]["goal"] = "I"
        case "missing_reset":
            row["demands"].pop(2)
        case "stale_on_submission":
            row = revision()
            # The new request arrived before the old cancellation flag was set.
            row["requests"][1]["submitted_at"] = 8.99
            row["revision_to_new_action_ms"] = 5.01
        case "late_publication":
            row = revision()
            row["decoding"][0]["published"].append([9.55, "E"])
        case "old_version":
            row = revision()
            row["actions"][-1]["version"] = 1
            for b in row["boundaries"][-2:]:
                b["version"] = 1
        case "unknown_version":
            row["decoding"][0]["version"] = True
        case "false_interrupt":
            row["actions"][0].update(interrupted=True, checks=[])
        case "page_event":
            row["received"][0]["event"] = "D"
        case "missing_page":
            row["received"].pop(0)
        case "missing_open":
            row["opened"] = "D"
        case "clock":
            row["boundaries"][0]["at"] = 6
        case "nan":
            row["demands"][1][0] = float("nan")
        case "misreported_time":
            row["first_action_ms"] = 9
        case "early_buffered":
            row["mode"] = "buffered"
    with pytest.raises(ValueError):
        audit.audit_trial(row)


def archive(tmp_path, fault=None):
    order = [
        {
            "run": f"r{r:02d}-c{c:03d}-{m}",
            "round": r,
            "case": c,
            "mode": m,
            "seed": c,
            "flipped": bool(c % 2),
            "task": {"prompt": "fixture only", "revision": ""},
        }
        for r in range(1, 5)
        for c in range(200, 216)
        for m in audit.ARMS
    ]
    manifest = {"suite": "protocol", "order": order}
    if fault == "partial":
        order.pop()
    if fault == "duplicate":
        order[-1] = order[0]
    if fault == "suite":
        manifest["suite"] = "fixed"
    rows = [{**history(item["mode"]), **item} for item in order]
    if fault == "order":
        rows.reverse()
    if fault == "missing":
        del rows[-1]["demands"]
    if fault == "extra":
        rows.append(rows[-1])
    path = tmp_path / "input.jsonl.gz"
    header = {
        "format": "openskydive.paired.v1",
        "manifest": manifest,
        "warmup_trials": [{}],
    }
    with gzip.open(path, "wt", encoding="utf8") as stream:
        for row in (header, *rows):
            stream.write(json.dumps(row) + "\n")
    return path


def test_cli_aggregate_only(tmp_path, monkeypatch):
    path = archive(tmp_path)
    monkeypatch.setattr(audit, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["audit", "--archive", str(path)])
    audit.main()
    text = (tmp_path / "protocol-demand.json").read_text(encoding="utf8")
    assert "fixture only" not in text and "r01-c" not in text and str(path) not in text
    result = json.loads(text)
    assert result["archive_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [arm["trials"] for arm in result["arms"].values()] == [64] * 4
    assert result["arms"]["prefix"]["dispatch_before_decode_end"] == 64
    assert result["arms"]["prefix"]["open_before_decode_end"] == 0


@pytest.mark.parametrize(
    "fault", ["duplicate", "suite", "partial", "order", "extra", "missing"]
)
def test_archive_requires_complete_protocol(tmp_path, fault):
    with pytest.raises(ValueError):
        audit.audit_archive(archive(tmp_path, fault))
