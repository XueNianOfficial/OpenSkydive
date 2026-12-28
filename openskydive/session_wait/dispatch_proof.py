"""Check launch evidence from supplied bytes. Never issue a process operation."""

from dataclasses import asdict
from datetime import datetime, timedelta
from json import loads

from ..check_forward.chain import utc
from ..check_forward.store import fingerprint
from .accounting import NAMES
from .authorization import FINISH, issuance
from .binding import Link, file_hash
from .initial import LIMIT as INITIAL_LIMIT
from .initial import MAX_CHECKS, Cpu
from .interval import FRESH, SECOND, SPAN, nonnegative, require
from .review import Intent
from .streams import Opening, line, pin


def _operations(raw):
    require(type(raw) is bytes and raw.endswith(b"\n"), "torn operation at release")
    entries = []
    for serial, buf in enumerate(raw.splitlines(keepends=True), 1):
        item = loads(buf)
        require(
            type(item) is list
            and len(item) == 3
            and type(item[1]) is str
            and line([serial, *item[1:]]) == buf,
            "wrong release journal framing",
        )
        entries.append(item[1:])
    return entries


def _initial(entries, decision):
    """Reject an impossible loop before issuance, even if 'joint' is present.

    These are necessary constraints available in the operation stream. The
    caller must still review the original rows and checks independently.
    """
    _, at, rows = decision
    anchor = Cpu(**entries[1][1])
    checks = (len(entries) - 3) // 2
    require(
        15 <= checks <= MAX_CHECKS
        and anchor.at <= FRESH
        and SPAN <= at <= INITIAL_LIMIT
        and (rows - 1) * FRESH >= SPAN,
        "impossible joint admission",
    )
    cursor = streak = 0
    last = anchor.at
    for i in range(checks):
        step = entries[2 * i + 2][1]
        sample = Cpu(**entries[2 * i + 3][1])
        require(
            type(step) is list
            and len(step) == 4
            and nonnegative(step[0])
            and step[0] == i + 1
            and nonnegative(step[1])
            and anchor.at <= step[1] <= last + FRESH
            and step[1] + SECOND <= sample.at <= at
            and nonnegative(step[2])
            and cursor <= step[2] <= rows
            and step[3] is True,
            "invalid entry before joint admission",
        )
        dt, idle, ticks = sample.delta(anchor)
        require(dt <= FRESH, "missing cumulative CPU interval")
        good = 900_000_000 <= dt <= 1_250_000_000 and 100 * idle >= 65 * ticks
        streak = streak + 1 if good else 0
        anchor, last, cursor = sample, step[1], step[2]
    require(streak >= 15, "insufficient terminal CPU intervals")


def _released(entries, index, prior, earliest, latest, cursor):
    (a, header), (b, recorded), (c, take) = entries
    require(
        (a, b, c) == ("claim", "written", "take")
        and type(recorded) is dict
        and type(take) is list
        and len(take) == 5,
        "missing positive launch disposition",
    )
    item = Intent(**recorded)
    require(
        item.index == index
        and item.previous == prior
        and line(header) == line([index, prior, item.cursor, item.checked])
        and line(recorded) == line(asdict(item))
        and nonnegative(take[0])
        and take[0] == index
        and nonnegative(take[1])
        and earliest <= item.checked <= item.written <= take[1] <= latest
        and nonnegative(take[2])
        and take[2] >= item.cursor > 0
        and item.cursor >= cursor
        and (take[1] > item.written or take[2] == item.cursor)
        and take[3] is take[4] is True,
        "different intent, order or release",
    )
    return item, take[2]


def release(raw, opening, links, index, issued):
    """Match the journal through the active child to the independent receipt chain.

    `issued` is absolute. Before issuance the caller supplies its current clock.
    Initial admission and guard decisions still require full stream review.
    """
    require(
        type(opening) is Opening
        and type(links) is tuple
        and nonnegative(index)
        and index == len(links) < len(NAMES)
        and nonnegative(issued)
        and opening.origin <= issued < opening.origin + opening.before,
        "missing or late active release",
    )
    entries = _operations(raw)
    pos = len(entries) - (4 * index + 3)
    require(
        pos >= 5
        and entries[0] == ["opening", pin(opening)]
        and entries[1][0] == "baseline"
        and [entry[0] for entry in entries[2 : pos - 1]]
        == ["entry", "cpu"] * ((pos - 3) // 2)
        and entries[pos - 1][0] == "decision",
        "unbound release history",
    )
    decision = entries[pos - 1][1]
    require(
        type(decision) is list
        and len(decision) == 3
        and decision[0] == "joint"
        and nonnegative(decision[1])
        and nonnegative(decision[2])
        and decision[2] > 0,
        "missing joint admission",
    )
    _initial(entries[:pos], decision)
    prior, earliest, cursor = opening.manifest, decision[1], decision[2]
    seen = {prior}
    for i, link in enumerate(links):
        require(
            type(link) is Link
            and link.index == i
            and link.prior == prior
            and link.receipt not in seen
            and link.at <= issued,
            "wrong previous link at release",
        )
        at = link.at - opening.origin
        # Even the bare observation interval occupies ten seconds. The next
        # fresh segment begins strictly after this append and the exit check.
        _, cursor = _released(
            entries[pos : pos + 3], i, prior, earliest, at - 10 * SECOND, cursor
        )
        require(
            at > earliest
            and line(entries[pos + 3]) == line(["linked", [i, link.receipt, at]]),
            "unconfirmed predecessor at release",
        )
        prior, earliest = link.receipt, at + SPAN + 1
        cursor += 1 + (SPAN + FRESH - 1) // FRESH
        seen.add(prior)
        pos += 4
    intent, _ = _released(
        entries[pos:], index, prior, earliest, issued - opening.origin, cursor
    )
    return intent


def check_clocks(receipt, issued, linked):
    """Independently check the UTC reads following zero, close and durable append."""
    stop = utc(receipt["stop"])
    zero, closed = utc(receipt["drained_utc"]), utc(receipt["closed_utc"])
    require(
        type(linked) is datetime
        and linked.utcoffset() == timedelta(0)
        and issued <= zero < stop - timedelta(seconds=FINISH)
        and zero <= closed <= utc(receipt["end"]) <= linked < stop,
        "inconsistent UTC drain, close or link",
    )


def check_directory(ctx, intent, entry, *, earliest, linked=None):
    """Verify issuance even if the session failed before writing a receipt.

    An empty, released directory can occur before ticket creation. Other
    incomplete evidence is deliberately insufficient for a whole-series claim.
    """
    files = entry["files"]
    require(
        type(files) is dict and (linked is None or "receipt" in entry),
        "missing directory inventory or linked receipt",
    )
    if "ticket" not in entry:
        require(not files and set(entry) == {"files"}, "missing ticket for child files")
        return None
    ticket = entry["ticket"]
    issued = issuance(ctx, intent, ticket, earliest=earliest)
    require(file_hash(ticket) == files.get("ticket.json"), "different directory ticket")
    if "receipt" not in entry:
        return None
    receipt = entry["receipt"]
    require(
        receipt["start"] == issued.isoformat()
        and receipt["stop"] == ticket["stop"]
        and receipt["ticket"] == fingerprint(ticket)
        and receipt["name"] == ticket["name"]
        and nonnegative(receipt["index"])
        and receipt["index"] == ticket["index"]
        and "failure" not in receipt
        and "job_errors" not in receipt
        and "cleanup_sample" not in receipt
        and file_hash(receipt) == files.get("receipt.json"),
        "contradictory receipt or issuance clock",
    )
    check_clocks(receipt, issued, linked)
    return linked
