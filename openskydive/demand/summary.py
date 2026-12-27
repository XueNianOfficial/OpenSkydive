"""Summaries of original elapsed times, covered frame IDs and paired query outcomes."""

from collections import Counter, defaultdict
from itertools import product

from . import evidence
from .queries import timely
from .timeline import HORIZONS, MODES, MS, require

ARMS = ("H", "P4")
VARIANTS = tuple(f"{mode}{h}" for mode, h in product(MODES, HORIZONS))
ENDINGS = ("get", "reject", "issue", "sent", "close", "cap")
PRIMARY = "V12"


def distribution(durations):
    series = list(durations)
    xs = sorted(v for v in series if v is not None)
    require(all(type(n) is int and n >= 0 for n in xs), "invalid elapsed time")

    def quantile(rank):
        if not xs:
            return None
        # Integer interpolation numerator, in twentieths of a nanosecond.
        i, r = divmod((len(xs) - 1) * rank, 20)
        j = min(i + 1, len(xs) - 1)
        return ((20 - r) * xs[i] + r * xs[j]) / (20 * MS)

    return {
        "n": len(series),
        "measured": len(xs),
        "under_30_ms": sum(map(timely, xs)),
        "p50_ms": quantile(10),
        "p95_ms": quantile(19),
    }


def by_session(w, flags, sites):
    marks = list(w["marks"].values())
    frames = w["covered_by"]
    ends, unique, roles = Counter(), Counter(), Counter()
    roles_by_index = list(sites.values())
    for mark in marks:
        causes = [kind for kind, _ in mark["causes"]]
        ends.update(set(causes))
        if len(causes) == 1:
            unique.update(causes)
        roles[roles_by_index[mark["call"]]] += 1
    links = sum(len(m["covered"]) for m in marks)
    require(
        links == sum(map(len, frames.values()))
        and all(owners == sorted(set(owners)) and owners for owners in frames.values()),
        "incorrect mark-frame associations",
    )
    return {
        "marks": len(marks),
        "with_successor": sum(m["has_next"] for m in marks),
        "covering": sum(bool(m["covered"]) for m in marks),
        "links": links,
        "multiple_owners": sum(len(ids) > 1 for ids in frames.values()),
        "ties": sum(len(m["causes"]) > 1 for m in marks),
        "end_reasons": {k: ends[k] for k in ENDINGS},
        "sole_reason": {k: unique[k] for k in ENDINGS},
        "calls": dict(sorted(roles.items())),
        "union_ns": w["union_ns"],
        "length_sum_ns": sum(m["u"] - m["t"] for m in marks),
        "covered": evidence.counts(flags, frames),
    }


def combine(rows):
    """Retain every zero count; don't use Counter addition, which drops zeros."""
    out = Counter()
    for row in rows:
        out.update(row)
    return {k: int(n) for k, n in sorted(out.items())}


def windows(sessions, label):
    entries = [s["coverage"][label] for s in sessions]
    rows = [s["windows"][label] for s in sessions]
    fields = [k for k, v in entries[0].items() if type(v) is int]
    groups = ("end_reasons", "sole_reason", "calls", "covered")
    out = {
        "sessions": len(sessions),
        **{k: sum(x[k] for x in entries) for k in fields},
        **{k: combine(x[k] for x in entries) for k in groups},
        "duration": distribution(
            m["u"] - m["t"] for r in rows for m in r["marks"].values()
        ),
    }
    require(
        out["marks"] == sum(out["sole_reason"].values()) + out["ties"]
        and out["marks"] == sum(out["calls"].values())
        and out["union_ns"] <= out["length_sum_ns"]
        and out["marks"] >= out["with_successor"] >= out["covering"]
        and out["links"] >= out["covered"]["frames"] >= out["multiple_owners"]
        and (label.startswith("G") or out["calls"].get("check", 0) == out["marks"]),
        "inconsistent window totals",
    )
    return out


def describe_query(query):
    cross = query["cross"]
    return {
        "timely": query["timely"],
        "cross": cross is not None,
        "adjacent_cross": cross == query["anchor"] + 1,
        "more_than_one_intervening": query["intervening"] > 1,
        "later_cross": cross is not None and cross > query["anchor"] + 1,
        "skipped": bool(query["skipped"]),
        "correct": query["correct"],
    }


def one_arm(records):
    entries = [describe_query(q) for q in records]
    result = {
        "n": len(records),
        **combine(entries),
        "times": {
            k: distribution(q["times_ns"][k] for q in records)
            for k in records[0]["times_ns"]
        },
    }
    for label in VARIANTS:
        counts = combine(q["flags"][label] for q in records)
        by_cross = Counter(
            (
                "absent"
                if q["cross"] is None
                else "next"
                if q["cross"] == q["anchor"] + 1
                else "later",
                q["flags"][label]["marked"],
                q["flags"][label]["initial_only"],
                q["flags"][label]["anchor_covers_cross"],
            )
            for q in records
        )
        # Explicit mutually exclusive strata show where the conjunction fails.
        classes = [
            {
                "cross": kind,
                "marked": mark,
                "initial_only": trigger,
                "anchor_covers_cross": covers,
                "n": n,
            }
            for (kind, mark, trigger, covers), n in sorted(by_cross.items())
        ]
        require(
            counts["match"] <= counts["initial_only"] <= counts["marked"]
            and counts["match"] <= counts["anchor_covers_cross"]
            and counts["anchor_covers_cross"] <= counts["any_covers_cross"]
            and counts["any_covers_cross"] <= result["cross"]
            and counts["match"] <= result["adjacent_cross"]
            and by_cross["next", True, True, True] == counts["match"]
            and sum(by_cross.values()) == len(records),
            "invalid query match counts",
        )
        result[label] = {**counts, "intersections": classes}
    return result


def pairs(sessions):
    keyed = defaultdict(dict)
    for s in sessions:
        for q in s["queries"]:
            key = s["wave"], s["layout"], s["run"], q["job"], q["position"]
            require(s["arm"] not in keyed[key], "duplicate arm")
            keyed[key][s["arm"]] = (s, q)
    result = {}
    for key, data in sorted(keyed.items()):
        require(set(data) == set(ARMS), "missing query partner")
        (hs, h), (ps, p) = (data[a] for a in ARMS)
        require(
            hs["session"] == ps["session"]
            and all(h[k] == p[k] for k in ("condition", "reread", "target", "route")),
            "differing paired tasks",
        )
        result[key] = (h, p)
    return result


def memberships(key, pair):
    wave, layout, _, _, position = key
    h, p = pair
    yield "all"
    yield f"wave{wave}"
    yield f"layout_{layout}"
    yield f"wave{wave}_{layout}"
    yield ("resume", "switch")[position]
    yield "one_read" if h["reread"] == "none" else "reread"
    if h["reread"] != "none":
        yield h["reread"]
    status = {
        (True, True): "both",
        (True, False): "H_only",
        (False, True): "P4_only",
        (False, False): "neither",
    }[h["timely"], p["timely"]]
    yield "timely_" + status


def matrix(bits):
    seen = Counter()
    for pair in bits:
        require(
            len(pair) == 2 and all(type(b) is bool for b in pair),
            "invalid pair flags",
        )
        seen[pair] += 1
    return {
        "both": seen[True, True],
        "H_only": seen[True, False],
        "P4_only": seen[False, True],
        "neither": seen[False, False],
    }


def paired(cells):
    return {
        "n": len(cells),
        "timely": matrix((h["timely"], p["timely"]) for h, p in cells),
        **{
            label: matrix(
                (h["flags"][label]["match"], p["flags"][label]["match"])
                for h, p in cells
            )
            for label in VARIANTS
        },
    }


def study(sessions):
    table = pairs(sessions)
    require(len(table) == 528, "wrong number of pairs")
    grouped = defaultdict(list)
    for key, pair in table.items():
        for label in memberships(key, pair):
            grouped[label].append(pair)
    for session in sessions:
        if session["arm"] == "H":
            for q in session["queries"]:
                key = (
                    session["wave"],
                    session["layout"],
                    session["run"],
                    q["job"],
                    q["position"],
                )
                grouped[f"session{session['session']}"].append(table[key])
    require(
        all(
            len(grouped[k]) == 264
            for k in ("wave1", "wave2", "resume", "switch", "session0", "session1")
        )
        and len(grouped["one_read"]) == 480
        and len(grouped["reread"]) == 48
        and len(grouped["revision"]) == len(grouped["displacement"]) == 24,
        "incomplete registered strata",
    )
    by_arm = {}
    for side, arm in enumerate(ARMS):
        blocks = [s for s in sessions if s["arm"] == arm]
        queries = [qs[side] for qs in table.values()]
        strata = {k: [pair[side] for pair in group] for k, group in grouped.items()}
        for b in (False, True):
            strata["timely" if b else "remaining"] = [
                q for q in queries if q["timely"] == b
            ]
            strata["primary_match" if b else "other"] = [
                q for q in queries if q["flags"][PRIMARY]["match"] == b
            ]
        by_arm[arm] = {
            "sessions": len(blocks),
            "calls": combine(Counter(s["sites"].values()) for s in blocks),
            "frames": combine(s["total"] for s in blocks),
            "rejects": sum(len(s["rejects"]) for s in blocks),
            "ties": sum(len(s["clock_ties"]) for s in blocks),
            "coverage": {label: windows(blocks, label) for label in VARIANTS},
            "queries": {
                k: one_arm(items) if items else {"n": 0}
                for k, items in sorted(strata.items())
            },
        }
    return {
        "arms": by_arm,
        "paired": {k: paired(xs) for k, xs in sorted(grouped.items())},
    }
