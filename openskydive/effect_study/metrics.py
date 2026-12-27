"""Separate historical navigation timing, image availability and offline predictions."""

from collections import Counter, defaultdict
from itertools import pairwise
from statistics import median

from ..page_study.metrics import LIMIT, paired_delta, stats
from ..paired.evidence import require
from ..relay.model import RESULTS
from ..stripe_study.timing import MS, p95
from . import boundary, features, inputs

MATCHES = ("before_only", "verified_only", "both", "neither")
STEPS = (
    "same_rgb",
    "returned",
    "published",
    "current",
    "same_source",
    "verification_read",
)
ROLES = ("BV", "BX", *inputs.CONTROLS)
STAGES = (
    "skipped",
    "cached",
    "cache_other_rgb",
    "encoded",
    "unpublished",
    "closing",
    "published",
    "old_at_signal",
    "current_at_signal",
    "source_before_sent",
    "read",
    "rejected",
)


def complete(counter, keys):
    return {k: counter[k] for k in keys}


def signed(values):
    """Offsets may be negative; they never inherit the latency success test."""
    series = list(values)
    xs = [v for v in series if v is not None]
    require(all(type(v) is int for v in xs), "non-integer offset")
    return {
        "total": len(series),
        "measured": len(xs),
        "p50": median(xs) / MS if xs else None,
        "p95": float(p95(xs) / MS) if xs else None,
    }


def milestones(a):
    v = a["verified"]
    return {
        "sent": a["sent"],
        "start": v["start"],
        "return": v["end"],
        "publish": v["view"]["published"],
        "read": v["view"]["read"],
        "accept": a["accepted"],
    }


def durations(a):
    v = a["verified"]
    o = v["view"]
    points = [
        a["issue"],
        a["sent"],
        v["start"],
        v["end"],
        o["start"],
        *o["reader"],
        o["end"],
        o["published"],
        o["read"],
        *a["effect"],
        a["accepted"],
    ]
    names = (
        "dispatch",
        "wait",
        "capture",
        "encode_queue",
        "reader_queue",
        "reader",
        "resume",
        "publish",
        "read",
        "to_effect",
        "effect",
        "after_effect",
    )
    require(points == sorted(points), "non-monotone verification")
    return dict(
        zip(
            names,
            [y - x for x, y in pairwise(points)],
            strict=True,
        )
    )


def timing(actions):
    rows = [milestones(a) for a in actions]
    parts = [durations(a) for a in actions]
    return {
        **{
            origin: {
                k: stats(x[k] - a[origin] for a, x in zip(actions, rows, strict=True))
                for k in rows[0]
                if origin != "sent" or k != "sent"
            }
            for origin in ("query_start", "issue", "sent")
        },
        "parts": {k: stats(p[k] for p in parts) for k in parts[0]},
    }


def status(x, sent):
    o = x["view"]
    if o is None:
        return ["skipped"]
    state = ["cached" if o["cached"] else "encoded"]
    if o["cached"] and x["rgb"] != o["source_rgb"]:
        state.append("cache_other_rgb")
    if o["source_start"] < sent:
        state.append("source_before_sent")
    if o["published"] is None:
        state.append("unpublished")
    else:
        state.append("published")
        if o["closing"]:
            state.append("closing")
        elif o["generation"] == o["signal_generation"]:
            state.append("current_at_signal")
        else:
            state.append("old_at_signal")
    if o["read"] is not None:
        state.append("read")
    if o["rejects"]:
        state.append("rejected")
    return state


def progress(a, x):
    """Intersect conditions within the same capture before aggregating by action."""
    if x["rgb"] != a["verified"]["rgb"]:
        return []
    result = ["same_rgb"]
    if x["end"] > a["sent"]:
        return result
    result.append("returned")
    o = x["view"]
    if o is None or o["published"] is None or o["published"] > a["sent"]:
        return result
    result.append("published")
    if o["closing"] or o["generation"] != o["signal_generation"]:
        return result
    result.append("current")
    if o["cached"] or o["source"] != x["seq"] or o["source_rgb"] != x["rgb"]:
        return result
    result.append("same_source")
    if o["read"] is not None and a["verified"]["seq"] == x["seq"]:
        result.append("verification_read")
    return result


def by_tag(a, x, tag):
    if tag == "complete_during":
        return "during" in x["tags"] and x["end"] <= a["sent"]
    if tag == "both_boundaries":
        return {"cross_issue", "cross_sent"} <= set(x["tags"])
    return tag == "all_selected" or tag in x["tags"]


def scope(actions, tag):
    """Compute action-level unions and frame-level counts, including empty selections."""
    stages, steps, matched = Counter(), Counter(), Counter()
    observed, achieved, hits = Counter(), Counter(), Counter()
    counts = Counter()
    accepted = 0
    accepted_actions = 0
    frames = []
    pairs = {}
    projections = {}
    by_relation = defaultdict(Counter)
    for a in actions:
        seen, taken, relations = set(), set(), set()
        n = 0
        any_accept = False
        for x, call in zip(a["images"], a["calls"][1:-3], strict=True):
            if not by_tag(a, x, tag):
                continue
            require(
                call["pair"] == "BX" and call["seq"][1] == x["seq"],
                "wrong picture for BX",
            )
            val = call["verdict"]
            frames.append(x)
            n += 1
            relation = x["relation"]
            mapped = inputs.combination(a, a["before"], x)
            require(pairs.setdefault(mapped, val) == val, "mismatched duplicate")
            projections[features.signature(call)] = val
            accepted += val == "accept"
            any_accept |= val == "accept"
            matched[relation] += 1
            relations.add(relation)
            by_relation[relation][val] += 1
            stage = status(x, a["sent"])
            step = progress(a, x)
            stages.update(stage)
            steps.update(step)
            seen.update(stage)
            taken.update(step)
        counts[n] += 1
        accepted_actions += any_accept
        achieved.update(taken)
        observed.update(seen)
        hits.update(relations)
    n = len(frames)
    require(
        sum(matched.values())
        == n
        == sum(stages[k] for k in ("skipped", "encoded", "cached"))
        and stages["published"] + stages["unpublished"] + stages["skipped"] == n
        and sum(stages[k] for k in ("current_at_signal", "old_at_signal", "closing"))
        == stages["published"],
        "overlapping frame groups",
    )
    return {
        "actions": len(actions),
        "represented": len(actions) - counts[0],
        "per_action": {str(k): v for k, v in sorted(counts.items())},
        "frames": n,
        "rgb": len({x["rgb"] for x in frames}),
        "matches": complete(matched, MATCHES),
        "actions_matching": complete(hits, MATCHES),
        "status": complete(stages, STAGES),
        "actions_with_status": complete(observed, STAGES),
        "steps": complete(steps, STEPS),
        "actions_reaching_step": complete(achieved, STEPS),
        "offline_accepted": accepted,
        "actions_with_offline_accept": accepted_actions,
        "verdicts": {k: complete(by_relation[k], RESULTS) for k in MATCHES},
        "unique_pairs": len(pairs),
        "unique_affine_inputs": len(projections),
        "affine_verdicts": complete(Counter(projections.values()), RESULTS),
        "unique_verdicts": complete(Counter(pairs.values()), RESULTS),
        "offsets_ms": {
            origin: {
                k: signed(x[origin][i] for x in frames)
                for i, k in enumerate(("start", "end", "publish"))
            }
            for origin in ("from_issue", "from_sent")
        },
    }


def first_after(a):
    """Labels describe the evidence recorded on that first post-return frame."""
    seq = a["groups"]["first_after"]
    if not seq:
        return "missing"
    f = next(x for x in a["images"] if x["seq"] == seq[0])
    require(
        f["seq"] <= a["verified"]["seq"],
        "verification preceded first post-return frame",
    )
    if f["seq"] == a["verified"]["seq"]:
        return "verified"
    states = status(f, a["sent"])
    return next(
        k
        for k in (
            "skipped",
            "unpublished",
            "closing",
            "old_at_signal",
            "rejected",
            "cached",
            "current_at_signal",
        )
        if k in states
    )


def interventions(actions):
    all_calls = defaultdict(list)
    intersections = Counter()
    for a in actions:
        recognized = []
        for (role, b, v), call in zip(inputs.cases(a), a["calls"], strict=True):
            same = call["locate"] == [a["kind"], a["input"]]
            all_calls[role].append((inputs.combination(a, b, v), call, same))
            if role != "BX" and call["verdict"] == "accept":
                recognized.append(role)
        intersections["+".join(recognized) or "none"] += 1
    result = {}
    for role in ROLES:
        records = all_calls[role]
        decisions = Counter()
        matched = Counter()
        unique = {}
        projections = {}
        for key, call, same in records:
            value = call["verdict"]
            projections[features.signature(call)] = value
            decisions[value] += 1
            if same:
                matched[value] += 1
            require(
                unique.setdefault(key, value) == value, "inconsistent unique verdict"
            )
        result[role] = {
            "n": len(records),
            "unique_pairs": len(unique),
            "unique_affine_inputs": len(projections),
            "affine_verdicts": complete(Counter(projections.values()), RESULTS),
            "verdicts": complete(decisions, RESULTS),
            "same_action": complete(matched, RESULTS),
            "unique_verdicts": complete(Counter(unique.values()), RESULTS),
        }
    return {"predictions": result, "accepted_together": dict(intersections)}


def summarize(actions):
    if not actions:
        return {"n": 0}
    return {
        "n": len(actions),
        "before_equals_verified": sum(
            a["before"]["rgb"] == a["verified"]["rgb"] for a in actions
        ),
        "before_rgb": len({a["before"]["rgb"] for a in actions}),
        "verified_rgb": len({a["verified"]["rgb"] for a in actions}),
        "first_after": dict(Counter(first_after(a) for a in actions)),
        "features": features.report(actions),
        "timing_ms": timing(actions),
        "groups": {
            k: scope(actions, k)
            for k in (
                "all_selected",
                *boundary.TAGS,
                "complete_during",
                "both_boundaries",
            )
        },
        **interventions(actions),
    }


def strategy(a):
    during = [x for x in a["images"] if "during" in x["tags"]]
    steps = {k for x in during for k in progress(a, x)}
    return {
        "has_during": bool(during),
        **{k: k in steps for k in STEPS},
        "first_is_verified": first_after(a) == "verified",
        "verified_within_30_from_issue": a["accepted"] - a["issue"] < LIMIT,
        "verified_within_30_from_sent": a["accepted"] - a["sent"] < LIMIT,
        **{
            c["pair"]: c["verdict"] == "accept"
            for c in a["calls"]
            if c["pair"] in inputs.CONTROLS
        },
    }


def paired(actions):
    table = {}
    for a in actions:
        pair = table.setdefault(tuple(a["key"]), {})
        require(a["arm"] not in pair, "duplicate source arm")
        pair[a["arm"]] = a
    require(all(set(v) == {"H", "P4"} for v in table.values()), "broken action pairs")
    rows = [(v["H"], v["P4"]) for v in table.values()]
    contrasts = defaultdict(Counter)
    for left, right in rows:
        h, p = strategy(left), strategy(right)
        for k in h:
            contrasts[k][h[k], p[k]] += 1
    return {
        "n": len(rows),
        "counts_both_H_P4_neither": {
            k: [c[True, True], c[True, False], c[False, True], c[False, False]]
            for k, c in contrasts.items()
        },
        "paired_ms": {
            origin: {
                k: paired_delta(
                    (milestones(h)[k] - h[origin], milestones(p)[k] - p[origin])
                    for h, p in rows
                )
                for k in milestones(rows[0][0])
                if origin != "sent" or k != "sent"
            }
            for origin in ("query_start", "issue", "sent")
        }
        if rows
        else {},
    }


def report(rows, outputs):
    actions = [{**a, "calls": r["calls"]} for a, r in zip(rows, outputs, strict=True)]
    strata = {
        "all": actions,
        "page": [],
        "open": [],
        "open_foreground": [],
        "open_different": [],
        "open_direct": [],
        "open_after_page": [],
    }
    for a in actions:
        strata[a["kind"]].append(a)
        if a["kind"] == "open":
            strata[
                "open_foreground"
                if a["event"]["window"] == a["goal"]
                else "open_different"
            ].append(a)
            strata["open_after_page" if a["key"][-1] else "open_direct"].append(a)
    return {
        arm: {
            key: summarize([a for a in xs if arm == "pooled" or a["arm"] == arm])
            for key, xs in strata.items()
        }
        for arm in ("H", "P4", "pooled")
    } | {"paired": {k: paired(xs) for k, xs in strata.items()}}
