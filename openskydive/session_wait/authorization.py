"""Private wait01 identity checks. No network, activation or process creation.

The host must authenticate the discussion, source bytes and new receipts before
supplying their pins. Shape and timing alone cannot establish permission.
"""

from datetime import datetime, timedelta
from re import fullmatch

from ..check_forward.chain import utc
from ..check_forward.store import fingerprint, stable
from .accounting import NAMES
from .assignments import BASE, DESIGN, PROTOCOL_TREE, STUDY, Design
from .binding import EDGE, SCOPE, STAGE, Context, _ticket
from .interval import SECOND, nonnegative, require
from .review import Intent
from .streams import PLAN, Opening, pin, valid_pin

SERIES = 2700
WORKER = 2760
SLOT = 2940
CHILD = 45
FINISH = 5
BEFORE = (SERIES - CHILD) * SECOND
RESERVE = timedelta(seconds=CHILD + 10)
RECEIPTS = (
    "synthetic_receipt",
    "synthetic_review",
    "preflight_receipt",
    "preflight_review",
)
EVENTS = ("proposal", "approval", "confirmation")


def appointment(booking, expected, sources, design):
    """Check a single appointment against independently supplied input identities."""
    require(
        type(booking) is type(sources) is dict
        and type(design) is Design
        and valid_pin(expected)
        and fingerprint(booking) == expected
        and sources["study"] == STUDY
        and sources["base"] == BASE
        and sources["protocol_tree"] == PROTOCOL_TREE
        and sources["schedule"] == PLAN
        and sources["edge"] == EDGE
        and fullmatch(r"[a-f0-9]{40}", sources["revision"])
        and sources["revision"] != BASE
        and valid_pin(sources["runtime"]),
        "different booking, tree or interpreter",
    )
    start, stop = utc(booking["open"]), utc(booking["stop"])
    require(
        timedelta(seconds=WORKER + 30) < stop - start <= timedelta(seconds=SLOT)
        and booking["stage"] == STAGE
        and booking["study"] == STUDY
        and booking["scope"] == SCOPE
        and booking["revision"] == sources["revision"]
        and booking["sources"] == fingerprint(sources)
        and booking["spec"] == fingerprint(design.spec())
        and booking["design"] == DESIGN
        and booking["schedule"] == PLAN
        and booking["single_use"] is booking["idle_monitor"] is True
        and booking["resume"] is booking["replacement"] is False,
        "different wait01 scope or time budget",
    )
    refs = [booking[k] for k in ("discussion", "permit", *RECEIPTS)]
    require(
        all(map(valid_pin, refs)) and len(set(refs)) == len(refs),
        "missing independent wait01 approvals or reviews",
    )
    discussion = booking["events"]
    require(type(discussion) is list and len(discussion) == 3, "missing discussion")
    last_id, last_time = 0, None
    for kind, event in zip(EVENTS, discussion, strict=True):
        require(type(event) is list and len(event) == 4, "invalid discussion event")
        name, number, digest, stamp = event
        when = utc(stamp)
        require(
            name == kind
            and type(number) is int
            and number > last_id
            and valid_pin(digest)
            and (last_time is None or last_time <= when),
            "missing or reordered external confirmation",
        )
        last_id, last_time = number, when
    require(
        start <= last_time < stop
        and len({row[2] for row in discussion}) == len(EVENTS)
        and fingerprint({"issue": 2, "events": discussion, "permit": booking["permit"]})
        == booking["discussion"],
        "unbound or out-of-window confirmation",
    )
    return start, stop, last_time


def manifest(booking, expected, sources, design, parent, at):
    start, stop, confirmed = appointment(booking, expected, sources, design)
    require(
        nonnegative(parent)
        and parent > 0
        and start <= confirmed <= utc(at)
        and utc(at) + timedelta(seconds=SERIES) < stop,
        "outside the series window",
    )
    return {
        "stage": STAGE,
        "study": STUDY,
        "booking": booking,
        "sources": sources,
        "parent": parent,
        "start": at,
        "names": list(NAMES),
        "planned": design.rows(),
    }


def context(value, opening, *, expected, sources, design, parent):
    """Rebuild the full manifest. A child receives no decisions as launch authority."""
    target = manifest(
        value["booking"], expected, sources, design, parent, value["start"]
    )
    require(
        type(opening) is Opening
        and opening.before == BEFORE
        and fingerprint(target) == opening.manifest
        and stable(value) == stable(target),
        "different opening or manifest",
    )
    return Context(
        opening,
        expected,
        parent,
        sources["revision"],
        sources["runtime"],
        value["booking"]["open"],
        value["booking"]["stop"],
    )


def issue(context, intent, name, issued, wall):
    """Issue exactly the ticket shape expected by the independent receipt check."""
    require(
        type(context) is Context
        and type(intent) is Intent
        and type(wall) is datetime
        and wall.utcoffset() == timedelta(0)
        and nonnegative(issued)
        and issued < context.opening.origin + context.opening.before
        and utc(context.first) <= wall
        and wall + RESERVE < utc(context.stop),
        "insufficient time to start this position",
    )
    ticket = {
        "stage": STAGE,
        "study": STUDY,
        "schedule": PLAN,
        "scope": SCOPE,
        "booking": context.booking,
        "manifest": context.opening.manifest,
        "opening": pin(context.opening),
        "revision": context.revision,
        "edge": EDGE,
        "runtime": context.runtime,
        "parent": context.parent,
        "prior": intent.previous,
        "intent": pin(intent),
        "index": intent.index,
        "name": name,
        "issued": issued,
        "stop": (wall + timedelta(seconds=CHILD)).isoformat(),
    }
    _ticket(context, intent.index, name, intent.previous, intent, ticket)
    return ticket


def issuance(ctx, intent, ticket, *, earliest):
    """Recheck the complete ticket against the actual UTC issuance rule."""
    require(
        type(ctx) is Context
        and type(intent) is Intent
        and 0 <= intent.index < len(NAMES)
        and type(ticket) is dict
        and type(earliest) is datetime
        and earliest.utcoffset() == timedelta(0),
        "missing issuance evidence",
    )
    # The writer sets stop exactly CHILD seconds after its UTC reading.
    wall = utc(ticket["stop"]) - timedelta(seconds=CHILD)
    require(wall >= earliest, "overlapping or early session ticket")
    expected = issue(ctx, intent, NAMES[intent.index], ticket["issued"], wall)
    require(stable(ticket) == stable(expected), "different issued ticket")
    return wall


def child_identity(context, name, ticket, *, key, prior, intent, at, wall, earliest):
    """The child and its owner must agree before importing any model code."""
    require(
        type(intent) is Intent
        and intent.previous == prior
        and _ticket(context, intent.index, name, prior, intent, ticket) == key
        and nonnegative(at)
        and ticket["issued"] <= at < ticket["issued"] + (CHILD - FINISH) * SECOND
        and ticket["issued"] < context.opening.origin + context.opening.before
        and type(wall) is datetime
        and wall.utcoffset() == timedelta(0)
        and issuance(context, intent, ticket, earliest=earliest)
        <= wall
        < utc(ticket["stop"]) - timedelta(seconds=FINISH),
        "different child intent, ticket, chain or clock",
    )
