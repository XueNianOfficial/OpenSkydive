"""Synthetic trace: a replacement, two refusals in one read and an unpublished result."""

import gzip
import json
from decimal import Decimal

import pytest

from openskydive.routing import archive, join, lookup, reference, summary

MS = 1_000_000
IDENTITY = {
    "batch": "synthetic",
    "run": "s0",
    "session": 0,
    "arm": "H",
    "layout": 1,
    "wave": 1,
}


def fixture():
    # These values exercise joins. They do not model an actual scheduling policy.
    captures, observations, work, frames = [], [], [], []
    sites = {
        1: "initialization",
        2: "initialization",
        3: "initialization",
        4: "query",
        6: "check",
        9: "check",
    }
    for i in range(1, 13):
        start = 10 * (i - 1) if i < 12 else 105
        end = start + (10 if i == 12 else 5)
        key = f"{i:064x}"
        captures.append({"seq": i, "start": start, "end": end, "rgb": key})
        displayed = None
        flags = ["changed"] if i > 1 else []
        if i not in (5, 12):
            cache = i in (7, 8)
            src = 6 if cache else i
            flags.append("cache" if cache else "forward")
            first = 5 if i == 6 else i
            generation = int(i >= 6)
            envelope = {
                "seq": i,
                "source": src,
                "source_start": 10 * (src - 1),
                "entry_seq": first,
                "entry": 10 * first - 4,
                "start": start + 6,
                "end": start + (8 if i == 11 else 7),
                "generation": generation,
                "reason": "cache" if cache else "normal",
            }
            if i != 11:
                envelope.update(
                    published_at=start + 8,
                    signal_generation=2 if i == 10 else generation,
                    signal_closing=False,
                )
                flags.append("published")
                if i != 10:
                    flags.append("live")
            span = None
            if not cache:
                span = [(start + 6) * MS, (start + 7) * MS]
                work.append({"start": start + 6, "end": start + 7})
            observations.append(envelope)
            displayed = {
                "source": src,
                "start": (start + 6) * MS,
                "end": envelope["end"] * MS,
                "published_at": None if i == 11 else (start + 8) * MS,
                "reason": envelope["reason"],
                "generation": generation,
                "signal_generation": envelope.get("signal_generation"),
                "reader": span,
            }
        else:
            flags.append("no_observation")
        if i in (7, 8):
            flags.append("rejected")
        if i in sites:
            flags.extend(["delivered", "source"])
            if i > 1:
                flags.append("changed_source")
            if i in (6, 9):
                flags.append("check_source")
            if i == 4:
                flags.append("initial_source")
        if i == 11:
            flags.append("discarded")
        frames.append(
            {
                "seq": i,
                "start": start * MS,
                "end": end * MS,
                "rgb": key,
                "flags": flags,
                "observation": displayed,
            }
        )

    def rd(seq, start, after, minimum, src=None):
        return {
            "seq": seq,
            "source": src or seq,
            "start": start,
            "after": after,
            "boundary": after,
            "generation": int(seq >= 6),
            "min_seq": minimum,
            "end": (seq * 10) - 1,
        }

    calls = [
        rd(1, 1, 0, 0),
        rd(2, 11, 10, 0),
        rd(3, 21, 20, 0),
        rd(4, 30, 29, 0),
        rd(6, 50, 49, 4),
        rd(9, 61, 49, 6),
    ]
    raw = {
        "end": 91,
        "producer_end": {
            "closing_at": 107,
            "drained_at": 116,
            "latest": 10,
            "generation": 2,
            "unpublished": [11],
        },
        "captures": captures,
        "readings": observations,
        "reads": calls,
        "timings": {"cpu_reader": work},
        "rejects": [rd(7, 61, 49, 6, 6), rd(8, 61, 49, 6, 6)],
        "commands": [
            {"seq": 1, "purpose": "init_work"},
            {"seq": 2, "purpose": "init_backup"},
            {"seq": 3, "purpose": "init_active"},
            {"seq": 4, "version": 1},
        ],
        "transactions": [],
        "requests": [{"submitted_at": 29}],
        "actions": [
            {
                "seq": 4,
                "issue": 42,
                "sent": 49,
                "kind": "open",
                "checks": [
                    {"seq": 6, "at": 60, "verdict": "wait"},
                    {"seq": 9, "at": 90, "verdict": "accept"},
                ],
            }
        ],
        "queries": [
            {
                "first_command": 3,
                "command": 3,
                "initial_seq": 4,
                "displaced": False,
                "first_action": 0,
                "action_end": 1,
                "start": 29,
                "end": 91,
            }
        ],
    }
    old = {
        **IDENTITY,
        "closing": 107 * MS,
        "sites": {str(i): s for i, s in sites.items()},
        "frames": frames,
        "total": {
            "frames": 12,
            "changed": 11,
            "forward": 8,
            "cache": 2,
            "no_observation": 2,
            "published": 9,
            "live": 8,
            "rejected": 2,
            "delivered": 6,
            "source": 6,
            "changed_source": 5,
            "check_source": 2,
            "initial_source": 1,
            "discarded": 1,
        },
        "calls": [
            {
                "seq": c["seq"],
                "source": c["source"],
                "min_seq": c["min_seq"],
                **{k: c[k] * MS for k in ("start", "end", "after", "boundary")},
            }
            for c in calls
        ],
        "rejects": [[69 * MS, 5, 7], [79 * MS, 5, 8]],
        "actions": [{"kind": "open", "issue": 42 * MS, "sent": 49 * MS}],
        "queries": [
            {
                "delivered": 4,
                "source": 4,
                "entry_index": 3,
                "route": ["open"],
                "correct": True,
                "timely": True,
                "position": 0,
                "job": 0,
                "clock_ns": {
                    "submitted": 29 * MS,
                    "query": 29 * MS,
                    "entry": 30 * MS,
                    "read": 39 * MS,
                    "revision": None,
                    "first_issue": 42 * MS,
                    "accept": 90 * MS,
                    "end": 91 * MS,
                },
            }
        ],
    }
    return raw, old


def decimal_copy(record):
    return json.loads(archive.line(record), parse_float=Decimal)


def test_independent_trace_and_all_counters():
    raw, old = fixture()
    expected = lookup.reconstruct(IDENTITY, raw, old)
    observed = join.session(IDENTITY, raw, old)
    lookup.equal(expected, observed)
    group = summary.group([observed])
    lookup.equal(reference.table([expected]), decimal_copy(group))
    refused = group["rejections"]
    assert (refused["n"], refused["calls"], refused["multiple"]) == (2, 1, 1)
    assert all(
        r["calls_all_hit"] == r["calls_with_hit"] == 1
        for r in refused["conditions"].values()
    )
    assert group["conditions"]["E/risk"]["n"] == 3
    assert group["conditions"]["E/risk"]["same_rejection"] == 2
    assert group["conditions"]["E/risk"]["forward"] == 1
    assert group["classes"]["T"]["closed"]["n"] == 1
    assert group["replaced"]["entry"]["no_observation"] == 1
    assert group["replaced"]["final"]["check_source"] == 1
    assert group["actions"]["open"]["after_wait"]["skipped"] == 2
    assert group["actions"]["open"]["after_wait"]["skipping"] == 1
    assert group["actions"]["open"]["after_wait"]["rejection_to_read"]["p50_ms"] == 15
    assert group["queries"]["first_issue"]["p50_ms"] == 13
    assert group["queries"]["accept"]["p50_ms"] == 61


def test_late_get_is_a_miss_even_for_the_original_rejection():
    raw, old = fixture()
    for item in (raw["reads"][-1], *raw["rejects"]):
        item["start"] = 67
    old["calls"][-1]["start"] = 67 * MS
    expected = lookup.reconstruct(IDENTITY, raw, old)
    observed = join.session(IDENTITY, raw, old)
    lookup.equal(expected, observed)
    report = summary.group([observed])
    lookup.equal(reference.table([expected]), decimal_copy(report))
    rule = report["rejections"]["conditions"]["E/risk"]
    assert rule["hits"] == rule["misses"] == 1
    assert rule["calls_with_hit"] == 1 and not rule["calls_all_hit"]
    assert rule["outcomes"] == {"idle": 1, "hit": 1}
    assert report["actions"]["open"]["after_wait"]["before_entry"] == 1
    assert report["classes"]["E"]["idle"]["unassigned_rejection"] == 1


@pytest.mark.parametrize(
    "section,key,field,wrong",
    [
        ("captures", 7, "rgb", "damaged"),
        ("readings", 4, "entry_seq", None),
        ("readings", 4, "entry_seq", 4),
        ("readings", 5, "generation", 0),
        ("readings", 5, "source", 4),
        ("readings", 5, "signal_closing", True),
        ("readings", 5, "published_at", 70),
        ("readings", 5, "source_start", 49),
        ("readings", 7, "signal_generation", 2),
        ("readings", 9, "signal_generation", 2),
        ("reads", 5, "generation", 0),
        ("reads", 5, "after", 51),
        ("rejects", 0, "start", 62),
        ("rejects", 0, "end", 80),
        ("queries", 0, "start", 28),
        ("requests", 0, "submitted_at", 28),
        ("actions", 0, "issue", 40),
        ("actions", 0, "sent", 50),
        ("actions", 0, "interrupted", True),
    ],
)
def test_either_method_detects_inconsistent_sources(section, key, field, wrong):
    raw, old = fixture()
    raw[section][key][field] = wrong
    for check in (lookup.reconstruct, join.session):
        with pytest.raises(ValueError):
            check(IDENTITY, raw, old)


@pytest.mark.parametrize(
    "when,closing,kind,owner,prior",
    [
        (4, 16, "idle", None, None),
        (5, 16, "tie", None, None),
        (6, 16, "check", 0, None),
        (7, 16, "tie", 0, None),
        (8, 16, "risk", 0, 1),
        (9, 16, "tie", 0, 1),
        (10, 16, "read", 1, 1),
        (11, 16, "tie", 1, 1),
        (11, 11, "closed", 1, 1),
        (12, 11, "closed", None, 1),
    ],
)
def test_strict_point_lookup(when, closing, kind, owner, prior):
    calls = [(5, 9, 1, 1), (9, 11, 2, 0)]
    answer = lookup.at_time(2, 3, when, calls, [(7, 1, 1)], closing)
    assert answer == {"at": when, "category": kind, "call": owner, "prior": prior}


@pytest.mark.parametrize(
    "values",
    [
        [],
        [None],
        [0],
        [1, 2, None],
        [30_000_000, 30_000_001, 29_999_999],
        [0, 1, 2, 9, 77, 78],
    ],
)
def test_integer_and_decimal_interpolation(values):
    lookup.equal(reference.elapsed(values), decimal_copy(summary.distribution(values)))


@pytest.mark.parametrize(
    "wrong", [True, -1, 0.001, Decimal("0.0000001"), Decimal("Infinity")]
)
def test_reference_needs_exact_ns(wrong):
    with pytest.raises(ValueError):
        lookup.ns(wrong)


@pytest.mark.parametrize(
    "value,corrupt",
    [
        (None, 0),
        (1, True),
        (0, Decimal(0)),
        (["x"], []),
        ({"x": None}, {}),
        ([1, 2], [2, 1]),
    ],
)
def test_structural_comparison_requires_identical_types(value, corrupt):
    with pytest.raises(ValueError):
        lookup.equal(value, corrupt)


@pytest.mark.parametrize(
    "field",
    [
        "https://example",
        "name@domain",
        "user",
        "tid",
        "token",
        "file_path",
        "a\\b",
        "文",
        "a" * 65,
    ],
)
def test_reject_non_projection_text(field):
    with pytest.raises(ValueError):
        archive.encode({field: 1}, [])


def test_synthetic_archive_is_exclusive_and_read_only(tmp_path):
    raw, old = fixture()
    item = join.session(IDENTITY, raw, old)
    data = {**archive.META, "summary": summary.group([item])}
    plain, compressed, count = archive.encode(data, [item])
    assert gzip.decompress(compressed) == plain and count > 50
    assert archive.encode(data, [item]) == (plain, compressed, count)
    dest = tmp_path / "synthetic.jsonl.gz"
    archive.write_new(dest, compressed)
    assert archive.verify(dest, plain)
    with pytest.raises(FileExistsError):
        archive.write_new(dest, b"")
    with pytest.raises(ValueError):
        archive.verify(dest, plain + b"\n")
    assert dest.read_bytes() == compressed
