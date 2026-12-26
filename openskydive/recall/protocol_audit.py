"""Audit publication, demand and dispatch timing in paired.v1 protocol journals.

This is a separate check of the recorded event stream. An open dispatch does
not imply that it succeeded. Language semantics and pixels are out of scope.
"""

import argparse
import gzip
import hashlib
import json
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np

from . import OUT
from .paired_archive import _decode

ARMS = ("prefix", "buffered", "symbolic", "complete")
GOALS = ("D", "E", "I")
ROUNDING = 0.000501  # Relay stores action and request times to three decimals.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timestamp(value):
    require(
        type(value) in (int, float) and math.isfinite(value) and value >= 0,
        "invalid time",
    )
    return value


def requests_and_publications(row):
    requests = row["requests"]
    revision = row["task"]["revision"]
    require(
        len(requests) == 1 + bool(revision)
        and requests[0]["text"] == row["task"]["prompt"]
        and (not revision or requests[1]["text"] == revision)
        and (requests[-1]["status"] == "stopped") == (revision == "停"),
        "request history",
    )
    require(requests[0]["submitted_at"] == 0, "wrong clock origin")
    traces = {}
    for trace in row["decoding"]:
        v = trace["version"]
        require(
            type(v) is int and 1 <= v <= len(requests) and v not in traces,
            "decoder version",
        )
        traces[v] = trace

    deadlines = {}
    for v, req in enumerate(requests, 1):
        require(type(req["version"]) is int and req["version"] == v, "request version")
        start = timestamp(req["submitted_at"])
        end = timestamp(req["end"]) + ROUNDING
        require(start < end, "request chronology")
        if v < len(requests):
            # The new submission precedes the old cancellation flag by a few us.
            cutoff = timestamp(requests[v]["submitted_at"])
            require(
                req["status"] == "cancelled"
                and start < cutoff <= timestamp(req["invalidated_at"]) <= end,
                "cancellation chronology",
            )
        else:
            require(
                req["invalidated_at"] is None
                and req["status"] in ("complete", "stopped", "failed"),
                "final request",
            )
            cutoff = end
        deadlines[v] = cutoff
        if req["status"] in ("stopped", "failed"):
            require(v not in traces, "unexpected decoder")
            if req["status"] == "failed":
                require(
                    row["mode"] in ("symbolic", "complete")
                    and any(
                        b["version"] == v and b["status"] == "abstain"
                        for b in row["bindings"]
                    ),
                    "missing abstention",
                )
            continue
        require(v in traces, "missing decoder")
        trace = traces[v]
        low, high = timestamp(trace["start"]), timestamp(trace["end"])
        require(start <= low <= high <= end, "decoder time")
        if row["mode"] != "prefix":
            low = high
        for at, code in trace["published"]:
            require(
                code in GOALS and low <= timestamp(at) < cutoff, "invalid publication"
            )
            low = at
    return traces, deadlines


def demand_windows(row, traces, deadlines):
    """A start consumes exactly one publication, even on a repeated target."""
    positions = {v: 0 for v in deadlines}
    times, windows = [], {}
    version, active = 0, None
    for i, (at, v, code) in enumerate(row["demands"]):
        require(type(v) is int and v in deadlines, "demand version")
        require(
            row["requests"][v - 1]["submitted_at"] <= timestamp(at) < deadlines[v]
            and (not times or times[-1] < at),
            "demand time",
        )
        times.append(at)
        if v != version:
            require(v == version + 1 and code is None, "missing demand reset")
            version = v
        elif code is None:
            require(active is not None, "unexpected demand reset")
        else:
            require(active is None and v in traces, "overlapping or unbound demand")
            published = traces[v]["published"]
            require(positions[v] < len(published), "missing publication")
            released, expected = published[positions[v]]
            require(released <= at and code == expected, "unpublished demand")
            positions[v] += 1
            windows[i] = (v, code)
        active = code
    require(version == len(deadlines) and active is None, "unclosed demand")
    for req in row["requests"]:
        if req["status"] == "complete":
            v = req["version"]
            require(
                positions[v] == len(traces[v]["published"]) > 0,
                "unconsumed publication",
            )
    return times, windows


def audit_trial(row):
    require(row["mode"] in ARMS, "unknown arm")
    traces, deadlines = requests_and_publications(row)
    times, windows = demand_windows(row, traces, deadlines)
    boundaries = row["boundaries"]
    require(len(boundaries) == 2 * len(row["actions"]), "boundary count")
    finished = set()
    issues, opened = [], []
    last = 0
    for i, (a, event) in enumerate(zip(row["actions"], row["received"], strict=True)):
        v, goal, kind = a["version"], a["goal"], a["kind"]
        require(type(v) is int and v in traces and kind in ("page", "open"), "action")
        pair = boundaries[2 * i : 2 * i + 2]
        for phase, b in zip(("issue", "sent"), pair, strict=True):
            require(
                type(b["version"]) is int
                and b["version"] == v
                and b["phase"] == phase
                and abs(timestamp(b["at"]) - timestamp(a[phase])) <= ROUNDING,
                "action boundary",
            )
        issue, sent = (b["at"] for b in pair)
        require(
            last <= issue <= sent and issue < deadlines[v],
            "stale or overlapping dispatch",
        )
        index = bisect_right(times, issue) - 1
        require(
            windows.get(index) == (v, goal) and index not in finished,
            "no active demand",
        )
        require(
            event["event"] == (">" if kind == "page" else goal)
            and event["outcome"] in ("applied", "ignored"),
            "misaligned browser event",
        )
        if kind == "open" and event["outcome"] == "applied":
            opened.append(event.get("redirected", goal))
        issues.append((issue, kind, v))
        last = sent
        if a.get("interrupted"):
            # A click issued before a revision may return after cancellation.
            require(
                v < len(deadlines)
                and deadlines[v] <= sent
                and times[index + 1] >= deadlines[v]
                and sent <= timestamp(row["requests"][v - 1]["end"]) + ROUNDING
                and not a["checks"],
                "invalid interrupted action",
            )
            finished.add(index)
            continue
        require(a["checks"], "missing action checks")
        for check in a["checks"]:
            require(last <= timestamp(check["at"]) + ROUNDING, "check chronology")
            last = check["at"]
        require(
            max(sent, last) <= min(times[index + 1], deadlines[v]) + ROUNDING,
            "action outlived demand",
        )
        verdict = a["checks"][-1]["verdict"]
        require(verdict in ("accept", "retry"), "missing final verdict")
        # Page changes and retries stay in the same demand window.
        if kind == "open" and verdict == "accept":
            finished.add(index)
    require(finished == windows.keys(), "unfinished demand")
    require("".join(opened) == row["opened"], "browser opens mismatch")

    def first(kind=None, version=None):
        return next(
            (
                t
                for t, k, v in issues
                if (kind is None or kind == k) and (version is None or version == v)
            ),
            None,
        )

    def revised(kind=None):
        at = first(kind, 2)
        return None if at is None else at - row["requests"][1]["submitted_at"]

    def early(kind=None):
        return any(
            (kind is None or k == kind) and t < traces[v]["end"] for t, k, v in issues
        )

    for field, actual in (
        ("first_action_ms", first()),
        ("revision_to_new_action_ms", revised()),
    ):
        require(
            row[field] is None
            if actual is None
            else abs(timestamp(row[field]) - actual) <= ROUNDING,
            "reported dispatch latency",
        )
    return {
        "demands": len(windows),
        "dispatches": len(issues),
        "open_dispatches": sum(k == "open" for _, k, _ in issues),
        "first_is_page": bool(issues) and issues[0][1] == "page",
        "dispatch_before_decode_end": early(),
        "open_before_decode_end": early("open"),
        "first_dispatch_ms": first(),
        "first_open_ms": first("open"),
        "revision_to_dispatch_ms": revised(),
        "revision_to_open_ms": revised("open"),
    }


def summarize(rows):
    result = {"trials": len(rows)}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        if key.endswith("_ms"):
            result[key] = {
                "n": len(values),
                "p50_p95": np.percentile(values, [50, 95]).round(3).tolist()
                if values
                else [],
            }
        else:
            result[key] = sum(values)
    return result


def audit_archive(path):
    groups = {arm: [] for arm in ARMS}
    remaining = {
        (r, c, arm) for r in range(1, 5) for c in range(200, 216) for arm in ARMS
    }
    with path.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
        raw.seek(0)
        with gzip.open(raw, "rt", encoding="utf8") as stream:
            try:
                header = _decode(stream.readline())
                doc = header["manifest"]
                require(
                    header["format"] == "openskydive.paired.v1"
                    and doc["suite"] == "protocol",
                    "wrong archive",
                )
                for item, line in zip(doc["order"], stream, strict=True):
                    row = _decode(line)
                    r, c, arm = item["round"], item["case"], item["mode"]
                    require(
                        type(r) is int
                        and type(c) is int
                        and (r, c, arm) in remaining
                        and item["run"] == f"r{r:02d}-c{c:03d}-{arm}"
                        and all(
                            type(item[k]) is type(row[k]) and item[k] == row[k]
                            for k in (
                                "round",
                                "case",
                                "mode",
                                "run",
                                "seed",
                                "flipped",
                                "task",
                            )
                        ),
                        "duplicate or mismatched trial",
                    )
                    remaining.remove((r, c, arm))
                    groups[arm].append(audit_trial(row))
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError("incomplete protocol evidence") from exc
    require(not remaining, "incomplete protocol suite")
    return {
        "archive_sha256": digest,
        "arms": {k: summarize(v) for k, v in groups.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    data = audit_archive(parser.parse_args().archive)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "protocol-demand.json"
    target.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(target.name)


if __name__ == "__main__":
    main()
