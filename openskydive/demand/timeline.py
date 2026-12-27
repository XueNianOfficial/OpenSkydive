"""Original capture and get clocks. Never simulate a delayed capture or change a clock."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

MS = 1_000_000
HORIZONS = (8, 12, 16)
MODES = ("V", "G")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ns(value):
    """Milliseconds in the source JSON have at most six places after the point."""
    require(type(value) in (int, float, Decimal), "non-numeric time")
    x = Decimal(str(value))
    require(x.is_finite() and x >= 0, "invalid clock")
    num, den = x.as_integer_ratio()
    stamp, extra = divmod(num * MS, den)
    require(not extra, "sub-nanosecond clock")
    return stamp


@dataclass(frozen=True)
class Call:
    start: int
    end: int
    after: int
    minimum: int

    @classmethod
    def parse(cls, read):
        minimum = read["min_seq"]
        start, end, after = (ns(read[k]) for k in ("start", "end", "after"))
        require(type(minimum) is int and minimum >= 0, "invalid minimum sequence")
        require(after <= start <= end, "invalid get clock")
        return cls(start, end, after, minimum)

    def active(self, t):
        return self.start < t < self.end

    def key(self):
        return self.start, self.after, self.minimum


def calls(reads, rejects):
    """Recover one interval per outer get, preserving all blocked attempts."""
    items, owners, ties = [], defaultdict(list), defaultdict(list)
    previous = 0
    for k, read in enumerate(reads):
        call = Call.parse(read)
        require(previous <= call.start, "overlapping or reordered outer gets")
        previous = call.end
        items.append(call)
        owners[call.key()].append(k)
        ties[call.start].append(("start", k))
        ties[call.end].append(("end", k))
    rejected = []
    for r in rejects:
        attempt = Call.parse(r)
        matches = [k for k in owners[attempt.key()] if attempt.end < items[k].end]
        require(len(matches) == 1, "orphan or ambiguous rejection")
        require(
            r["source"] <= attempt.minimum < r["seq"]
            and (not rejected or rejected[-1][0] <= attempt.end),
            "unexpected cache rejection",
        )
        rejected.append((attempt.end, matches[0], r["seq"]))
    return items, rejected, dict(ties)


def capture_times(captures):
    starts, ends = [], []
    for i, frame in enumerate(captures, 1):
        a, b = ns(frame["start"]), ns(frame["end"])
        require(
            type(frame["seq"]) is int
            and frame["seq"] == i
            and (not ends or ends[-1] <= a)
            and a <= b,
            "invalid serial capture order",
        )
        starts.append(a)
        ends.append(b)
    require(starts, "no captures")
    return starts, ends


def mark(starts, ends, items, ties, closing):
    """Use only the pending call and the frame that has just returned.

    Output (frame number, zero-based call index). The end clock is used only
    to tell whether the call is still in progress. No result identity enters.
    """
    tagged = {mode: {} for mode in MODES}
    coincident = {}
    k = 0
    for i, (a, t) in enumerate(zip(starts, ends, strict=True), 1):
        if t in ties:
            coincident[i] = ties[t]
        if t >= closing:
            continue
        while k < len(items) and items[k].end <= t:
            k += 1
        if k == len(items) or not items[k].active(t):
            continue
        call = items[k]
        if i > call.minimum and a >= call.after:
            tagged["G"][i] = k
            if call.minimum:
                tagged["V"][i] = k
    return tagged, coincident


def events(items, rejected, actions, closing):
    """Keep identities, including all simultaneous reasons for an interval end."""
    result = defaultdict(list)
    for k, item in enumerate(items):
        result[item.start].append(("get", k))
    for j, (at, _, _) in enumerate(rejected):
        result[at].append(("reject", j))
    for j, action in enumerate(actions):
        start, stop = ns(action["issue"]), ns(action["sent"])
        require(start <= stop <= closing, "invalid dispatch clock")
        result[start].append(("issue", j))
        result[stop].append(("sent", j))
    result[closing].append(("close", 0))
    return sorted(result), dict(result)


def intervals(tags, starts, ends, breakpoints, horizon):
    """Expand each original interval independently; coverage is half open."""
    require(horizon in HORIZONS, "unregistered duration")
    times, reasons = breakpoints
    rows = {}
    incoming = defaultdict(list)
    union = []
    for i, call in sorted(tags.items()):
        t = ends[i - 1]
        cap = t + horizon * MS
        j = bisect_left(times, t)
        require(j < len(times), "missing shutdown")
        u = min(cap, times[j])
        causes = list(reasons.get(u, ()))
        if cap == u:
            causes.append(("cap", horizon))
        require(causes and t <= u, "invalid interval end")
        stop = bisect_left(starts, u, lo=i)
        covered = list(range(i + 1, stop + 1))
        for f in covered:
            require(t <= starts[f - 1] < u, "out of interval start")
            incoming[f].append(i)
        rows[i] = {
            "call": call,
            "t": t,
            "u": u,
            "causes": causes,
            "has_next": i < len(starts),
            "covered": covered,
        }
        if t == u:
            continue
        if union and t <= union[-1][1]:
            union[-1][1] = max(union[-1][1], u)
        else:
            union.append([t, u])
    return {
        "marks": rows,
        "covered_by": dict(incoming),
        "interval_union": union,
        "union_ns": sum(end - start for start, end in union),
    }


def windows(row):
    """All variants on one original session, with no clocks shared across sessions."""
    starts, ends = capture_times(row["captures"])
    closing = ns(row["producer_end"]["closing_at"])
    items, rejected, ties = calls(row["reads"], row["rejects"])
    require(items and items[-1].end <= closing, "get after close")
    tags, coincident = mark(starts, ends, items, ties, closing)
    stops = events(items, rejected, row["actions"], closing)
    return {
        "clock_ties": coincident,
        "rejects": rejected,
        "windows": {
            f"{mode}{h}": intervals(tags[mode], starts, ends, stops, h)
            for mode in MODES
            for h in HORIZONS
        },
    }
