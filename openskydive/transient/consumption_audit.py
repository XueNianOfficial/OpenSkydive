"""Check a subscription against published identities, host times and raw grids."""

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields
from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..paired.publication_audit import PUBLICATION_SCHEMA, verify_publications
from ..relay import BUTTONS, STRIDE, WIDTH
from .consumer import ROLES, SCHEMA


def route(prediction):
    """Independently recover Relay's Search/page route from the original encoding."""
    scores = prediction["scores"]
    idx = 0 if scores[0] >= 0.5 else BUTTONS.index(">")
    if scores[idx] < 0.5:
        return "missing", None
    row, col = divmod(prediction["cells"][idx], WIDTH // STRIDE)
    return ("page" if idx else "open"), [
        col * STRIDE + STRIDE // 2,
        row * STRIDE + STRIDE // 2,
    ]


def checked_read(wake, cursor, source, upper):
    read, result = wake["read"], wake["decision"]
    fields(
        read,
        (
            "cursor",
            "after",
            "require_fresh",
            "start",
            "end",
            "seq",
            "source",
            "generation",
            "cached",
        ),
    )
    fields(result, ("at", "goal", "score", "kind", "xy"))
    expected = {
        "cursor": cursor,
        "after": 0,
        "require_fresh": True,
        "seq": wake["seq"],
        "source": source["seq"],
        "generation": 0,
        "cached": wake["seq"] != source["seq"],
    }
    require(
        typed_equal({k: read[k] for k in expected}, expected)
        and stamp_ns(wake["observed_at"])
        <= stamp_ns(read["start"])
        <= stamp_ns(read["end"])
        <= stamp_ns(result["at"])
        <= upper,
        "late read or changed returned prediction",
    )
    kind, xy = route(source)
    require(
        result["goal"] == "A"
        and typed_equal(result["score"], source["scores"][0])
        and result["kind"] == kind
        and typed_equal(result["xy"], xy),
        "localization differs from original grid",
    )


def check_subscription(row):
    """Account for all publications, including coalesced, pending and pre-goal ones."""
    require(
        row.get("publication_schema") == PUBLICATION_SCHEMA
        and row.get("publication_audit") is True,
        "require v2 signals",
    )
    pubs = list(verify_publications(row).values())
    readings = {r["seq"]: r for r in row["readings"]}
    role = row.get("role")
    log = row.get("subscription")
    fields(
        log,
        (
            "schema",
            "role",
            "notifications",
            "wakes",
            "start",
            "after_count",
            "start_seq",
            "stop",
            "through_count",
            "last_seq",
            "tail",
            "closing_set_at",
            "closing_at",
            "drained_at",
            "generation",
            *(("listener_start", "listener_end") if role != "P" else ()),
        ),
    )
    require(
        role in ROLES
        and log["role"] == role
        and log["schema"] == SCHEMA
        and type(log["wakes"]) is type(log["notifications"]) is list
        and typed_equal(log["generation"], 0)
        and pubs
        and all(p["fresh_generation"] == p["generation"] == 0 for p in pubs),
        "wrong subscription, type or generation",
    )
    begin, stop, close, drain = (
        stamp_ns(log[k]) for k in ("start", "stop", "closing_at", "drained_at")
    )
    require(
        0 <= stamp_ns(row["demands"][0][0]) <= begin <= stamp_ns(row["background_at"])
        and max(
            stamp_ns(row["decoding"][0]["end"]), stamp_ns(row["windows"][-1]["until"])
        )
        <= stop
        <= stamp_ns(row["observed_ms"])
        <= stamp_ns(log["closing_set_at"])
        <= close
        <= drain,
        "subscription outside demand or shutdown",
    )
    if pubs[-1]["status"] == "terminal_unpublished":
        last = pubs.pop()
        obs = readings[last["seq"]]
        require(
            last["terminal_reason"] == "closing"
            and last["closing"] is True
            and obs["reason"] != "cache"
            and stamp_ns(obs["start"])
            <= stop
            <= close
            <= stamp_ns(obs["end"])
            <= stamp_ns(last["terminal_at"])
            <= drain,
            "invalid in-flight discard",
        )
    start = log["after_count"]
    require(
        type(start) is int
        and 1 <= start <= len(pubs)
        and typed_equal(log["through_count"], len(pubs))
        and typed_equal(log["start_seq"], pubs[start - 1]["seq"])
        and typed_equal(log["last_seq"], pubs[-1]["seq"])
        and stamp_ns(pubs[start - 1]["published_at"]) <= begin
        and (start == len(pubs) or begin <= stamp_ns(pubs[start]["published_at"]))
        and stamp_ns(pubs[-1]["published_at"]) <= stop,
        "wrong subscription boundary or publication count",
    )
    notices, wakes = log["notifications"], log["wakes"]
    if role == "P":
        require(not notices and not wakes and log["tail"] == [], "passive subscription")
        return
    listening = stamp_ns(log["listener_start"])
    require(
        begin <= listening <= stop <= close <= stamp_ns(log["listener_end"]) <= drain
        and len(notices) == len(pubs) - start,
        "missing notifications or invalid listener lifetime",
    )
    position, cursor = start, log["start_seq"]
    handled = set()
    for wake in wakes:
        fields(
            wake,
            {
                "observed_at",
                "published_count",
                "skipped",
                "seq",
                "source",
                "generation",
            }
            | ({"read", "decision"} if role == "C" else set()),
        )
        count = wake["published_count"]
        require(
            type(count) is int and position < count <= len(pubs), "invalid wake order"
        )
        p = pubs[count - 1]
        upper = stamp_ns(pubs[count]["published_at"]) if count < len(pubs) else stop
        require(
            typed_equal(wake["skipped"], [x["seq"] for x in pubs[position : count - 1]])
            and all(typed_equal(wake[k], p[k]) for k in ("seq", "source", "generation"))
            and cursor < wake["seq"]
            and max(listening, stamp_ns(p["published_at"]))
            <= stamp_ns(wake["observed_at"])
            <= upper,
            "wake does not reference the latest eligible delivery",
        )
        if role == "C":
            checked_read(wake, cursor, readings[p["source"]], upper)
        cursor, position = wake["seq"], count
        handled.add(count)
    require(
        typed_equal(log["tail"], [p["seq"] for p in pubs[position:]]),
        "unaccounted publication tail",
    )
    by_count = {w["published_count"]: w for w in wakes}
    for i, notice in enumerate(notices, start):
        fields(notice, ("at", "seq", "coalesced"))
        pub = pubs[i]
        latest = by_count.get(i + 1)
        upper = stamp_ns(latest["observed_at"]) if latest else stop
        if i + 1 < len(pubs):
            upper = min(upper, stamp_ns(readings[pubs[i + 1]["seq"]]["entry"]))
        require(
            typed_equal(notice["seq"], pub["seq"])
            and notice["coalesced"] is (i > start and i not in handled)
            and stamp_ns(pub["published_at"]) <= stamp_ns(notice["at"]) <= upper,
            "invalid notification, timestamp or coalescing",
        )
