"""Original denominators, associations and clocks. No prospective latency estimates."""

from collections import Counter

from ..demand.summary import distribution
from .marker import CLASSES, CONDITIONS, require

KINDS = ("open", "page", "save")
FLAGS = (
    "changed",
    "forward",
    "cache",
    "no_observation",
    "published",
    "live",
    "source",
    "changed_source",
    "check_source",
    "initial_source",
    "discarded",
    "rejected",
)
ENDPOINTS = (
    "issue_to_publication",
    "issue_to_read",
    "issue_to_verdict",
    "sent_to_publication",
    "sent_to_read",
    "sent_to_verdict",
)


def use_counts(pairs):
    """Count the frame and its use, always keeping the original marker's owner."""
    counts = Counter(dict.fromkeys(FLAGS, 0))
    counts.update(
        dict.fromkeys(
            (
                "n",
                "same_rejection",
                "other_rejection",
                "unassigned_rejection",
                "same_source",
                "later_source",
                "unassigned_source",
                "changed_unencoded",
                "changed_unread",
            ),
            0,
        )
    )
    for mark, f in pairs:
        counts["n"] += 1
        counts.update(k for k in FLAGS if k in f["flags"])
        owner, used, rejected = mark["call"], f["source_call"], f["rejected_by"]
        if rejected is not None:
            if owner is None:
                counts["unassigned_rejection"] += 1
            else:
                counts[
                    "same_rejection" if rejected == owner else "other_rejection"
                ] += 1
        if used is not None:
            if owner is None:
                counts["unassigned_source"] += 1
            else:
                require(used >= owner, "evidence used before the waiting call")
                counts["same_source" if owner == used else "later_source"] += 1
        if "changed" in f["flags"]:
            counts["changed_unread"] += used is None
            counts["changed_unencoded"] += "no_observation" in f["flags"]
    require(
        counts["forward"] + counts["cache"] + counts["no_observation"] == counts["n"]
        and counts["rejected"]
        == counts["same_rejection"]
        + counts["other_rejection"]
        + counts["unassigned_rejection"]
        and counts["source"]
        == counts["same_source"] + counts["later_source"] + counts["unassigned_source"]
        and counts["changed_source"] + counts["changed_unread"] == counts["changed"],
        "incomplete mark accounting",
    )
    return dict(counts)


def grouped(pairs):
    groups = {k: [] for k in CLASSES}
    for mark, f in pairs:
        groups[mark["category"]].append((mark, f))
    return {k: use_counts(group) for k, group in groups.items()}


def disposition(sessions):
    stages = {"T": [], "E": [], "final": []}
    replaced = []
    for s in sessions:
        for frame in s["frames"]:
            stages["T"].append((frame["T"], frame))
            if (m := frame["E"]) is not None:
                output = s["frames"][frame["encoded"] - 1]
                require(output["entry"] == frame["seq"], "wrong replacement")
                stages["E"].append((m, frame))
                stages["final"].append((m, output))
                if frame["encoded"] != frame["seq"]:
                    replaced.append((m, frame, output))
    return {
        "classes": {k: grouped(v) for k, v in stages.items()},
        "replaced": {
            "entry": use_counts((m, f) for m, f, _ in replaced),
            "final": use_counts((m, f) for m, _, f in replaced),
        },
        "conditions": {
            c: use_counts(
                (m, f)
                for m, f in stages[c[0]]
                if m["category"]
                in (("risk",) if c.endswith("risk") else ("risk", "check"))
            )
            for c in CONDITIONS
        },
    }


def blocked(sessions, observed):
    refs = [(sid, r) for sid, s in enumerate(sessions) for r in s["rejects"]]
    per_call = Counter((sid, r["call"]) for sid, r in refs)
    attempts = [r for _, r in refs]
    by_condition = {}
    for name in CONDITIONS:
        counts = Counter(a["outcome"][name] for a in attempts)
        hits = Counter(
            (sid, r["call"]) for sid, r in refs if r["outcome"][name] == "hit"
        )
        require(
            counts["hit"] == observed[name]["same_rejection"]
            and counts["different_call"] == observed[name]["other_rejection"],
            "frame and rejection joins disagree",
        )
        by_condition[name] = {
            "outcomes": dict(sorted(counts.items())),
            "hits": counts["hit"],
            "misses": len(attempts) - counts["hit"],
            "calls_with_hit": len(hits),
            "calls_all_hit": sum(hits[k] == v for k, v in per_call.items()),
            "mark_to_rejection": distribution(
                a["mark_to_rejection"][name] for a in attempts
            ),
        }
    return {
        "n": len(refs),
        "calls": len(per_call),
        "multiple": sum(n > 1 for n in per_call.values()),
        "conditions": by_condition,
        "joint": {
            subset: dict(
                Counter(
                    r["outcome"]["T/" + subset] + ":" + r["outcome"]["E/" + subset]
                    for r in attempts
                )
            )
            for subset in ("risk", "all")
        },
        "next": {
            boundary: dict(
                Counter(
                    "missing"
                    if r[boundary] is None
                    else "earlier"
                    if r[boundary] < r["at"]
                    else "later"
                    if r[boundary] > r["at"]
                    else "equal"
                    for r in attempts
                )
            )
            for boundary in ("next_start", "next_end")
        },
        "to_read": distribution(r["to_read"] for r in attempts),
    }


def checks(pairs):
    rows = [c for _, c in pairs]
    first = [
        (s["frames"][c["first"] - 1]["T"], s["frames"][c["first"] - 1])
        for s, c in pairs
    ]
    later = [
        (s["frames"][c["first_later"] - 1]["T"], s["frames"][c["first_later"] - 1])
        for s, c in pairs
        if c["first_later"] is not None
    ]
    skipped = [
        (s["frames"][seq - 1]["T"], s["frames"][seq - 1])
        for s, c in pairs
        for seq in range(c["first"], c["source"])
    ]
    used = [
        (s["frames"][c["source"] - 1]["T"], s["frames"][c["source"] - 1])
        for s, c in pairs
    ]
    # All three frames are defined by this check, even if T observed a different call.
    # Keep actual call-matched use separate from what the marker could identify.
    rejected = [(s, s["rejects"][i]) for s, c in pairs for i in c["rejections"]]
    candidates = {}
    for name in CONDITIONS:
        selected = []
        for s, c in pairs:
            ids = c["marked"][name]
            require(
                all(type(i) is int and 1 <= i <= len(s["frames"]) for i in ids)
                and ids == sorted(set(ids)),
                "invalid or unordered check candidates",
            )
            for seq in ids:
                f = s["frames"][seq - 1]
                m = f[name[0]]
                require(
                    m is not None
                    and m["call"] == c["call"]
                    and (
                        m["category"] == "risk"
                        or name.endswith("/all")
                        and m["category"] == "check"
                    ),
                    "candidate belongs to another check or condition",
                )
                selected.append((m, f))
        candidates[name] = {
            **use_counts(selected),
            "calls": sum(bool(c["marked"][name]) for c in rows),
        }
    require(
        len(skipped) == sum(c["skipped"] for c in rows)
        and all(
            s["frames"][c["source"] - 1]["source_call"] == c["call"]
            and all(
                s["rejects"][i]["call"] == c["call"]
                and c["first"] <= s["rejects"][i]["seq"] < c["source"]
                for i in c["rejections"]
            )
            for s, c in pairs
        ),
        "check and frame accounting mismatch",
    )
    return {
        "n": len(rows),
        "before_entry": sum(c["available_before"] > 0 for c in rows),
        "at_entry": sum(c["at_entry"] > 0 for c in rows),
        "later_during_call": sum(c["later_during_call"] for c in rows),
        "later_missing": len(rows) - len(later),
        "later_after_exit": len(later) - sum(c["later_during_call"] for c in rows),
        "first_supplied": sum(c["first"] == c["source"] for c in rows),
        "later_supplied": sum(c["first_later"] == c["source"] for c in rows),
        "first_live_supplied": sum(c["first_live"] == c["source"] for c in rows),
        "skipped": len(skipped),
        "skipping": sum(c["skipped"] > 0 for c in rows),
        "publication_before_entry": sum(
            c["publication"] < s["calls"][c["call"]]["start"] for s, c in pairs
        ),
        "with_rejection": sum(bool(c["rejections"]) for c in rows),
        "rejections": len(rejected),
        "candidates": candidates,
        "hits": {
            name: sum(r["outcome"][name] == "hit" for _, r in rejected)
            for name in CONDITIONS
        },
        "first_frame": use_counts(first),
        "first_later_frame": use_counts(later),
        "skipped_frames": use_counts(skipped),
        "read_frame": use_counts(used),
        "entry_to_read": distribution(c["entry_to_read"] for c in rows),
        "rejection_to_read": distribution(r["to_read"] for _, r in rejected),
    }


def actions(pairs):
    items = [a for _, a in pairs]
    return {
        "n": len(items),
        "without_check": sum(not a["checks"] for a in items),
        "times": {k: distribution(a["times"][k] for a in items) for k in ENDPOINTS},
        "initial": checks([(s, a["checks"][0]) for s, a in pairs if a["checks"]]),
        "after_wait": checks([(s, c) for s, a in pairs for c in a["checks"][1:]]),
    }


def navigation(pairs):
    queries = [q for _, q in pairs]
    stages = {
        k: []
        for k in (
            "to_capture_start",
            "to_capture_end",
            "to_prediction",
            "to_publication",
            "to_read",
        )
    }
    for s, q in pairs:
        f = s["frames"][q["source"] - 1]
        o = f["observation"]
        for k, stamp in (
            ("to_capture_start", f["start"]),
            ("to_capture_end", f["T"]["at"]),
            ("to_prediction", o["end"]),
            ("to_publication", o["published_at"]),
            ("to_read", s["calls"][q["call"]]["end"]),
        ):
            stages[k].append(stamp - q["start"])
    revised = [q for q in queries if q["revision"] is not None]
    return {
        **{k: distribution(times) for k, times in stages.items()},
        **{
            k: distribution(q[k] for q in queries)
            for k in ("first_issue", "to_open_issue", "to_open_return", "accept")
        },
        **{
            "to_" + k: distribution(q[k] - q["start"] for q in queries)
            for k in ("first_proposal", "ready", "end")
        },
        **{
            "revision_to_" + k: distribution(
                q["start"] + q[k] - q["revision"] if q[k] is not None else None
                for q in revised
            )
            for k in ("first_issue", "accept")
        },
        "rereads": {
            reason: sum(q["reread"] == reason for q in queries)
            for reason in ("none", "revision", "displacement")
        },
    }


def group(sessions):
    require(sessions, "empty stratum")
    frames = disposition(sessions)
    rejections = blocked(sessions, frames["conditions"])
    kinds = {
        kind: actions(
            [(s, a) for s in sessions for a in s["actions"] if a["kind"] == kind]
        )
        for kind in KINDS
    }
    nc = sum(a[k]["n"] for a in kinds.values() for k in ("initial", "after_wait"))
    nr = sum(
        a[k]["rejections"] for a in kinds.values() for k in ("initial", "after_wait")
    )
    totals = use_counts((f["T"], f) for s in sessions for f in s["frames"])
    queries = [(s, q) for s in sessions for q in s["queries"]]
    for name, counts in frames["conditions"].items():
        slices = [
            a[position]
            for a in kinds.values()
            for position in ("initial", "after_wait")
        ]
        require(
            all(
                v["candidates"][name]["same_rejection"] == v["hits"][name]
                for v in slices
            )
            and all(
                sum(v["candidates"][name][k] for v in slices) == n
                for k, n in counts.items()
            ),
            "unbound candidate or rejection",
        )
    require(
        nc == totals["check_source"]
        and nr == totals["rejected"] == rejections["n"]
        and totals["initial_source"] == len(queries)
        and totals["source"] == sum(len(s["calls"]) for s in sessions)
        and sum(a["n"] for a in kinds.values())
        == sum(len(s["actions"]) for s in sessions),
        "call site accounting mismatch",
    )
    return {
        "sessions": len(sessions),
        "total": totals,
        "queries": navigation(queries),
        **frames,
        "rejections": rejections,
        "actions": kinds,
    }


def arm_summary(items):
    return {
        "all": group(items),
        **{
            key: {
                str(k): group([s for s in items if s[key] == k])
                for k in sorted({s[key] for s in items})
            }
            for key in ("wave", "layout", "session")
        },
    }


def report(sessions):
    arms = {
        name: arm_summary([s for s in sessions if s["arm"] == name])
        for name in ("H", "P4")
    }
    primary = {}
    for i, (name, arm) in enumerate(arms.items()):
        all_rows = arm["all"]
        total, q = all_rows["total"], all_rows["queries"]
        acts = all_rows["actions"]
        require(
            len(arm["wave"]) == len(arm["session"]) == 2
            and len(arm["layout"]) == 6
            and all_rows["sessions"] == 24
            and total["n"] == (7203, 6672)[i]
            and total["forward"] == (5967, 5680)[i]
            and total["published"] == (7178, 6648)[i]
            and total["live"] == (3678, 3463)[i]
            and total["discarded"] == 0
            and total["cache"] == (1211, 968)[i]
            and total["no_observation"] == (25, 24)[i]
            and total["source"] == (2459, 2462)[i]
            and total["check_source"] == (1307, 1310)[i]
            and total["rejected"] == (354, 365)[i]
            and total["initial_source"] == q["first_issue"]["measured"] == 528
            and q["first_issue"]["under_30_ms"] == (135, 156)[i]
            and q["to_open_issue"]["under_30_ms"] == (81, 96)[i]
            and q["to_open_return"]["under_30_ms"] == 0
            and q["rereads"] == {"none": 480, "revision": 24, "displacement": 24}
            and q["revision_to_first_issue"]["measured"] == 24
            and q["revision_to_first_issue"]["under_30_ms"] == 8
            and q["revision_to_accept"]["measured"] == 24
            and q["revision_to_accept"]["under_30_ms"] == 0
            and q["accept"]["measured"] == 528
            and q["accept"]["under_30_ms"] == 0
            and q["first_issue"]["p50_ms"] == (31.1472, 30.8957)[i]
            and q["first_issue"]["p95_ms"] == (72.31287, 68.234145)[i]
            and q["accept"]["p50_ms"] == (94.29025, 88.42775)[i]
            and q["accept"]["p95_ms"] == (176.19127, 169.73454)[i]
            and acts["open"]["n"] == 528
            and acts["page"]["n"] == 164
            and all(
                acts[k]["initial"]["first_supplied"] == acts[k]["n"]
                and acts[k]["after_wait"]["n"] == 0
                for k in ("page", "open")
            )
            and acts["save"]["n"] == 240
            and acts["save"]["without_check"] == 24
            and acts["save"]["after_wait"]["n"] == (399, 402)[i]
            and sum(acts["save"][k]["skipped"] for k in ("initial", "after_wait"))
            == (354, 365)[i],
            "historical denominators changed",
        )
        counts = all_rows["conditions"]["E/risk"]
        primary[name] = {
            "hits": counts["same_rejection"],
            "cross_call": counts["other_rejection"],
            "rejections": total["rejected"],
            "marks": counts["n"],
            "passes": counts["same_rejection"] == total["rejected"]
            and counts["other_rejection"] == 0,
        }
    return {
        "arms": arms,
        "primary": primary,
        "consider_separate_design": all(v["passes"] for v in primary.values()),
    }
