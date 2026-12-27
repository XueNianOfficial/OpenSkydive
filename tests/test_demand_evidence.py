"""Small invented clocks for lifetime, provenance, call-site and counting checks."""

from copy import deepcopy

import pytest

from openskydive.demand import evidence, timeline


def fresh(seq, start, end, *, published=True):
    obs = {
        "seq": seq,
        "source": seq,
        "source_start": (seq - 1) * 5,
        "start": start,
        "entry": start,
        "end": end,
        "reason": "normal",
        "generation": 1,
    }
    if published:
        obs.update(published_at=end, signal_generation=1, signal_closing=False)
    return obs


def rd(seq, start, end, minimum=0, source=None):
    return {
        "start": start,
        "end": end,
        "seq": seq,
        "source": seq if source is None else source,
        "min_seq": minimum,
        "after": 0,
        "boundary": 0,
        "generation": 1,
    }


@pytest.fixture
def toy():
    # First frame consumed, second refused (old source), third consumed after
    # the refusal, fourth never encoded, fifth drained on close.
    cache = fresh(2, 8, 9)
    cache.update(source_start=0, source=1, reason="cache")
    return {
        "captures": [
            {"seq": i + 1, "start": 5 * i, "end": 5 * i + 2, "rgb": key}
            for i, key in enumerate("aabbc")
        ],
        "readings": [
            fresh(1, 2, 3),
            cache,
            fresh(3, 12, 14),
            fresh(5, 22, 25, published=False),
        ],
        "reads": [rd(1, 0, 4), rd(3, 5, 15, 1)],
        "rejects": [rd(2, 5, 10, 1, 1)],
        "actions": [],
        "timings": {
            "cpu_reader": [
                {"start": 2, "end": 3},
                {"start": 12, "end": 13},
                {"start": 23, "end": 24},
            ]
        },
        "end": 22,
        "producer_end": {
            "closing_at": 23,
            "drained_at": 26,
            "latest": 3,
            "generation": 1,
            "unpublished": [5],
        },
    }


def test_frame_counts_overlap_without_promoting_a_discard(toy):
    obs, spans = evidence.observations(toy)
    attrs = evidence.flags(toy, {1: "query", 3: "check"}, obs, spans)
    assert evidence.counts(attrs, attrs) == {
        "frames": 5,
        "changed": 2,
        "forward": 3,
        "cache": 1,
        "no_observation": 1,
        "published": 3,
        "live": 3,
        "rejected": 1,
        "delivered": 2,
        "source": 2,
        "changed_source": 1,
        "initial_source": 1,
        "check_source": 1,
        "discarded": 1,
    }
    assert attrs[2]["rejected"] and attrs[2]["cache"] and not attrs[2]["source"]
    assert attrs[4]["no_observation"] and not attrs[4]["discarded"]
    assert attrs[5]["forward"] and attrs[5]["discarded"] and not attrs[5]["live"]
    assert not any(evidence.counts(attrs, []).values())
    two = evidence.counts(attrs, [3, 5])
    assert two["frames"] == two["changed"] == 2
    assert two["changed_source"] == two["discarded"] == 1


def test_pending_marks_ignore_labels_and_future_outcomes(toy):
    original = timeline.windows(toy)
    other = deepcopy(toy)
    other["captures"][1]["rgb"] = "completely-different"
    other["reads"][1].update(boundary=7, seq=7, source=4)
    other.pop("readings")
    other.pop("timings")
    assert timeline.windows(other) == original
    w = original["windows"]["V12"]
    assert list(w["marks"]) == [2, 3]
    assert w["marks"][2]["causes"] == [("reject", 0)]
    assert w["marks"][2]["covered"] == []  # frame 3 starts exactly at U
    assert w["marks"][3]["covered"] == [4, 5]
    assert w["marks"][3]["causes"] == [("close", 0)]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("readings", 0, "source"), True),
        (("readings", 0, "signal_closing"), True),
        (("readings", 0, "generation"), 0),
        (("readings", 0, "published_at"), 5),
        (("readings", 1, "seq"), 1),
        (("readings", 1, "reason"), "normal"),
        (("readings", 2, "signal_generation"), 0),
        (("readings", 2, "entry"), 8),
        (("readings", 2, "source_start"), 9),
        (("readings", 3, "signal_generation"), 1),
        (("timings", "cpu_reader", 1, "start"), 11),
        (("timings", "cpu_reader", 1, "end"), 15),
        (("timings", "cpu_reader", 2, "end"), 23),
        (("producer_end", "latest"), 5),
        (("producer_end", "drained_at"), 24),
        (("producer_end", "unpublished"), []),
        (("producer_end", "closing_at"), 21),
        (("producer_end", "generation"), 0),
        (("reads", 0, "seq"), 2),
        (("reads", 0, "end"), 10),
        (("reads", 1, "min_seq"), 3),
        (("reads", 1, "generation"), 2),
        (("reads", 1, "source"), 2),
        (("reads", 1, "boundary"), 11),
        (("rejects", 0, "source"), 2),
        (("rejects", 0, "seq"), 1),
        (("rejects", 0, "end"), 14),
        (("rejects", 0, "generation"), False),
    ],
)
def test_unbound_observations_stop_analysis(toy, path, value):
    item = toy
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = value
    with pytest.raises(ValueError):
        evidence.observations(toy)


def test_missing_real_inference_span(toy):
    toy["timings"]["cpu_reader"].pop()
    with pytest.raises(ValueError):
        evidence.observations(toy)


@pytest.fixture
def sites():
    reads = [rd(i, 4 * i, 4 * i + 1) for i in range(1, 11)]
    reads[5].update(min_seq=5, after=22)
    reads[6].update(min_seq=6, after=22)
    reads[7]["after"] = 31
    reads[9].update(min_seq=9, after=39)
    return {
        "reads": reads,
        "commands": [
            {"purpose": "init_work", "seq": 1},
            {"purpose": "init_backup", "seq": 2},
            {"purpose": "init_active", "seq": 3},
        ],
        "transactions": [{"seq": 4}],
        "actions": [
            {
                "kind": "save",
                "seq": 4,
                "draft_seq": 5,
                "sent": 22,
                "checks": [{"seq": 6}, {"seq": 7}],
            },
            {"kind": "open", "seq": 9, "sent": 39, "checks": [{"seq": 10}]},
        ],
        "queries": [
            {
                "version": 2,
                "initial_seq": 8,
                "start": 31,
                "first_command": 4,
                "command": 5,
                "displaced": False,
                "ready": 38,
            },
        ],
        "attempts": [
            {"kind": "navigate", "reason": "obsolete", "seq": 8, "owner": 1, "at": 34},
            {"kind": "navigate", "reason": "ready", "seq": 9, "owner": 2, "at": 37},
        ],
    }


def test_assign_draft_repeated_wait_and_reread_without_reusing_query(sites):
    classes = evidence.roles(sites)
    assert list(classes) == list(range(1, 11))
    assert list(classes.values()) == [
        *["initialization"] * 3,
        "foreground",
        "draft",
        "check",
        "check",
        "query",
        "revision",
        "check",
    ]
    sites["queries"][0].update(displaced=True, command=4)
    assert evidence.roles(sites) == {**classes, 9: "displacement"}


@pytest.mark.parametrize(
    "mode", ["missing", "draft", "previous", "after", "repeated", "reread", "both"]
)
def test_unclassified_or_ambiguous_calls_stop_analysis(sites, mode):
    match mode:
        case "missing":
            sites["attempts"].pop()
        case "draft":
            sites["actions"][0]["draft_seq"] = 4
        case "previous":
            sites["reads"][6]["min_seq"] = 5
        case "after":
            sites["reads"][6]["after"] = 29
        case "repeated":
            sites["reads"].append(rd(11, 45, 46))
        case "reread":
            sites["attempts"].append(sites["attempts"][-1].copy())
        case "both":
            sites["queries"][0]["displaced"] = True
    with pytest.raises(ValueError):
        evidence.roles(sites)
