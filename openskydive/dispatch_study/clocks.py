"""Within-request clocks. Physical crossings, permitted endpoints and scores are distinct."""

from itertools import pairwise

LIMIT = 30_000_000
ORIGINS = {"a": "arrival", "d": "d"}
PATH = {
    "sender": "arrival",
    "receive": "receive",
    "registration": "register_end",
    "writer": "work",
    "vision": "read",
    "proposal": "proposal",
    "dispatch": "issue",
}
STAGES = (
    "receive",
    "registered",
    "register_end",
    "work",
    "read_entry",
    "first_capture",
    "first_signal",
    "read",
    "proposal",
    "ready",
    "issue",
    "sent",
    "open_issue",
    "open_sent",
    "mutation",
    "first_apply",
    "apply",
    "first_accept_raw",
    "accept_raw",
    "accept",
    "commit",
    "completion",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) is int, "expected an integer")
    return value


def ordered(*stamps):
    require(
        all(type(t) is int for t in stamps)
        and all(a <= b for a, b in pairwise(stamps)),
        "missing, reversed or nonintegral clock",
    )


def one(items, message):
    matches = list(items)
    require(len(matches) == 1, message)
    return matches[0]


def offset(end, start):
    return None if end is None or start is None else number(end) - number(start)


def differences(start, ends):
    """Preserve every interval touching a gap as missing. Never bridge or clamp."""
    marks = [start, *ends.values()]
    ordered(*(stamp for stamp in marks if stamp is not None))
    spans = dict(zip(ends, (offset(b, a) for a, b in pairwise(marks)), strict=True))
    if None not in marks:
        require(sum(spans.values()) == marks[-1] - start, "incomplete time partition")
    return spans


def crossing(start, ends, cutoff):
    """Locate the first right endpoint at or beyond cutoff on a complete path."""
    ordered(start, *ends.values())
    require(start < number(cutoff), "threshold outside path origin")
    return next((name for name, end in ends.items() if end >= cutoff), "under30")


def phase(t, at):
    """Match original right margins even if an overdue sender has yet to insert."""
    if number(at) < number(t["arrival"]):
        return "early"
    for boundary, name in (
        ("close", "closed"),
        ("invalidated", "registered"),
        ("actual_until", "queued"),
        ("planned_until", "sender_late"),
    ):
        if at + 1 >= number(t[boundary]):
            return name
    return "live"


def live(t, at):
    return number(t["arrival"]) <= number(at) and at + 1 < number(t["until"])


def progress(row, origin, *, verified):
    """Retrospective existence and authority at the cutoff are orthogonal."""
    if not verified:
        known = row["status"] == "not_launched"
        return {
            "phase": None,
            "live": None,
            "planned_live": None,
            "stages": dict.fromkeys(STAGES, "not_launched" if known else "missing"),
        }
    t = row["times"]
    cutoff = t[ORIGINS[origin]] + LIMIT
    seen = {}
    for key in STAGES:
        at = t.get(key)
        if at is None:
            uncertain = row["status"] == "unknown" and key in (
                "apply",
                "mutation",
                "completion",
            )
            seen[key] = "missing" if uncertain else "never"
        elif number(at) < cutoff:
            seen[key] = "before"
        else:
            seen[key] = "at_limit" if at == cutoff else "not_yet"
    return {
        "phase": phase(t, cutoff),
        "live": live(t, cutoff),
        "planned_live": live(t, cutoff) and cutoff + 1 < number(t["planned_until"]),
        "stages": seen,
    }


def stages(row, origin):
    t = row["times"]
    start = number(t[ORIGINS[origin]])
    result = {}
    for name in STAGES:
        at = t.get(name)
        if at is None:
            continue
        elapsed = number(at) - start
        allowed = live(t, at) and (origin == "a" or at + 1 < number(t["planned_until"]))
        timely = allowed and 0 <= elapsed < number(row["deadline"])
        result[name] = {
            "elapsed": elapsed,
            "allowed": allowed,
            "timely": timely,
            "authorized_under30": timely and elapsed < LIMIT,
        }
    require(
        number(row["Y"]) == int("completion" in result)
        and number(row["T_" + origin])
        == int(result.get("completion", {}).get("timely", False)),
        "inconsistent completion score",
    )
    issue = t.get("issue")
    credited = bool(
        row["Y"]
        and issue is not None
        and 0 <= issue - start < LIMIT
        and (origin == "a" or issue + 1 < t["planned_until"])
    )
    require(
        number(row["first30_" + origin]) == int(credited),
        "inconsistent first-dispatch score",
    )
    return result


def paths(t, subdivisions):
    """A right-closed crossing convention is independent of the validity margin."""
    ordered(t["d"], t["wake"], t["arrival"], t["receive"])
    ordered(t["arrival"], t["notify"], t["notify_end"])
    ordered(
        t["receive"],
        t["register_start"],
        t["submit"],
        t["registered"],
        t["register_end"],
    )
    ends = {name: t.get(key) for name, key in PATH.items()}
    starts = dict(zip(ends, [t["d"], *list(ends.values())[:-1]], strict=True))
    spans = differences(t["d"], ends)
    fine = {}
    for name, points in subdivisions.items():
        require(name in PATH and points, "unknown subinterval")
        start = starts[name]
        require(
            start is not None
            and ends[name] is not None
            and list(points.values())[-1] == ends[name]
            and None not in points.values(),
            "subinterval outside its parent",
        )
        fine[name] = differences(start, points)
        require(sum(fine[name].values()) == spans[name], "different component sum")
    cuts = {}
    for origin, field in ORIGINS.items():
        start = t[field]
        cutoff = start + LIMIT
        elapsed = offset(t.get("issue"), start)
        detail = None
        if elapsed is None:
            label = "no_dispatch"
        elif None in ends.values():
            label = "incomplete"
        else:
            sections = spans.copy()
            if origin == "a":
                sections.pop("sender")
            require(sum(sections.values()) == elapsed, "different total latency")
            label = crossing(start, {k: ends[k] for k in sections}, cutoff)
            if label in subdivisions:
                detail = crossing(starts[label], subdivisions[label], cutoff)
                require(detail != "under30", "unresolved threshold crossing")
        cuts[origin] = {
            "cutoff": cutoff,
            "elapsed": elapsed,
            "phase": label,
            "detail": detail,
        }
    return {"spans": spans, "fine": fine, "cuts": cuts}


def distribution(values):
    """Linear interpolation in hundredths of one nanosecond, including signed deltas."""
    sample = sorted(number(x) for x in values if x is not None)
    n = len(sample)

    def quantile(p):
        if not n:
            return None
        left, fraction = divmod((n - 1) * p, 100)
        return (100 - fraction) * sample[left] + fraction * sample[min(left + 1, n - 1)]

    return {
        "observed": n,
        "missing": len(values) - n,
        "p50_x100": quantile(50),
        "p95_x100": quantile(95),
        "min": sample[0] if n else None,
        "max": sample[-1] if n else None,
    }
