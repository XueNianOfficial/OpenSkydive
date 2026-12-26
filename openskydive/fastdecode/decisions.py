"""Audit valid releases, preemption and the first verified application change."""

import argparse
from collections import Counter

from ..atlas.semantic import parse
from ..paired.archive import ARCHIVE, archived
from ..paired.audit import latency
from ..paired.evidence import load, require, write
from .live import live_arms, split_steps


def measurements(rows):
    stops = Counter()
    names = (
        "submit_to_publication",
        "publication_to_issue",
        "submit_to_issue",
        "direct_first_open",
        "first_open_accepted",
        "cancel_to_decode_end",
        "cancel_to_replacement_decode",
        "cancel_to_old_writer_end",
    )
    samples = {key: [] for key in names}
    prior = []
    for row in rows:
        reqs = row["requests"]
        actions = [
            (a, row["boundaries"][2 * i]["at"]) for i, a in enumerate(row["actions"])
        ]
        confirmed = next(
            (
                c["at"]
                for a, _ in actions
                if a["kind"] == "open"
                for c in a["checks"]
                if c["verdict"] == "accept"
            ),
            None,
        )
        samples["first_open_accepted"].append(confirmed)
        if actions and actions[0][0]["kind"] == "open":
            samples["direct_first_open"].append(actions[0][1])
        for q, ids, _ in split_steps(row):
            v = q["version"]
            request = reqs[v - 1]
            start = request["submitted_at"]
            first = next((t for a, t in actions if a["version"] == v), None)
            if q["published"]:
                at = q["published"][0][0]
                samples["submit_to_publication"].append(at - start)
                if first is not None:
                    samples["publication_to_issue"].append(first - at)
                    samples["submit_to_issue"].append(first - start)
            if q["cancelled"]:
                stops["cancelled_decodes"] += 1
                stops["discarded_non_eos"] += int(
                    len(ids) > q["tokens"] and ids[-1] not in (248044, 248046)
                )
                stops["discarded_eos"] += int(
                    len(ids) > q["tokens"] and ids[-1] in (248044, 248046)
                )
                samples["cancel_to_decode_end"].append(
                    q["end"] - request["invalidated_at"]
                )
        if len(reqs) == 2:
            t = reqs[0]["invalidated_at"]
            before = [(a, at) for a, at in actions if a["version"] == 1]
            stops["replaced_or_stopped"] += 1
            stops["with_earlier_input"] += int(bool(before))
            stops["early_timer"] += int(row["task"]["early"])
            stops["expired_issues"] += sum(
                at >= reqs[1]["submitted_at"] for _, at in before
            )
            if row["task"]["early"] and before:
                prior.append([row["run"], [a["kind"] for a, _ in before]])
            if t is not None:
                samples["cancel_to_old_writer_end"].append(reqs[0]["end"] - t)
                for q in row["decoding"]:
                    if q["version"] == 2:
                        samples["cancel_to_replacement_decode"].append(q["start"] - t)
    return {
        "counts": dict(stops),
        "early_prior_input": prior,
        "ms": {name: latency(seq) for name, seq in samples.items()},
    }


def matches(rows, left, right):
    pairs = {(r["case"], r["round"], r["mode"]): r for r in rows}
    counts = Counter()
    differences = []
    for (case, repeat, mode), ref in pairs.items():
        if mode != left:
            continue
        test = pairs[case, repeat, right]

        def versions(row):
            return {q["version"]: (q, ids) for q, ids, _ in split_steps(row)}

        a, b = versions(ref), versions(test)
        for v in sorted(a.keys() | b.keys()):
            if v not in a or v not in b:
                counts["unpaired"] += 1
                continue
            (p, x), (q, y) = a[v], b[v]
            require(p["prompt"] == q["prompt"], "prompt mismatch")
            if p["cancelled"] or q["cancelled"]:
                counts["cancelled_either"] += 1
                continue
            counts["completed"] += 1
            counts["same_ids"] += int(x == y)
            counts["same_raw"] += int(p["raw"] == q["raw"])

            def plan(t):
                if t["tokens"] == t["max_new_tokens"]:
                    return None
                try:
                    return parse(t["raw"])
                except ValueError:
                    return None

            u, w = plan(p), plan(q)
            counts["same_valid_plan"] += int(u is not None and u == w)
            if x != y or u is None or u != w:
                differences.append([ref["run"], test["run"], v, u, w])
    return {"counts": dict(counts), "different_ids_or_invalid_plans": differences}


def previous_version(row):
    """Trace the superseded writer even when a faster decoder reached EOS."""
    trace, ids, _ = next(split_steps(row))
    require(trace["version"] == 1, "missing original decode")
    cutoff = row["requests"][1]["submitted_at"]
    demands = [(at, goal) for at, v, goal in row["demands"] if v == 1 and goal]
    inputs = [
        (row["boundaries"][2 * i]["at"], a["kind"], a["goal"])
        for i, a in enumerate(row["actions"])
        if a["version"] == 1
    ]
    return {
        "run": row["run"],
        "replaced_ms": cutoff,
        "decode_cancelled": trace["cancelled"],
        "raw": trace["raw"],
        "ids": ids,
        "returned_tokens": trace["tokens"],
        "published": "".join(c for _, c in trace["published"]),
        "consumed": "".join(c for _, c in demands),
        "issued": [[kind, goal] for _, kind, goal in inputs],
        "late_publications": sum(at >= cutoff for at, _ in trace["published"]),
        "late_demands": sum(at >= cutoff for at, _ in demands),
        "late_issues": sum(at >= cutoff for at, _, _ in inputs),
    }


def revisions(rows, left, right):
    index = {
        (r["case"], r["round"], r["mode"]): r for r in rows if len(r["requests"]) == 2
    }
    pairs = []
    for (case, repeat, arm), ref in index.items():
        if arm != left:
            continue
        test = index[case, repeat, right]
        require(
            ref["requests"][0]["text"] == test["requests"][0]["text"],
            "original command mismatch",
        )
        pairs.append([previous_version(ref), previous_version(test)])
    return {
        "n": len(pairs),
        "differences": {
            k: sum(a[k] != b[k] for a, b in pairs)
            for k in (
                "decode_cancelled",
                "raw",
                "ids",
                "published",
                "consumed",
                "issued",
            )
        },
        "at_or_after_replacement": {
            k: sum(row[k] for pair in pairs for row in pair)
            for k in ("late_publications", "late_demands", "late_issues")
        },
        "pairs": pairs,
    }


def interrupted(name):
    _, rows, _ = archived(name)
    arms = live_arms(rows)
    return {
        f"{test}_vs_{ref}": revisions(rows, ref, test)
        for ref, test in zip(arms[:2], arms[2:], strict=True)
    }


def report(name):
    meta, rows, summary = archived(name)
    require(meta["manifest"]["suite"].startswith("speed-"), "expected a speed suite")
    arms = live_arms(rows)
    return {
        "arms": {
            arm: measurements([r for r in rows if r["mode"] == arm])
            for arm in summary["arms"]
        },
        "paired": {
            f"{test}_vs_{ref}": matches(rows, ref, test)
            for ref, test in zip(arms[:2], arms[2:], strict=True)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--revisions", action="store_true")
    args = parser.parse_args()
    for name in args.ids:
        data = interrupted(name) if args.revisions else report(name)
        suffix = "revisions" if args.revisions else "decisions"
        path = ARCHIVE / f"{name}-{suffix}.json"
        if path.exists():
            require(load(path) == data, "decision metrics changed")
        else:
            write(path, data)
        if args.revisions:
            for key, record in data.items():
                print(
                    name,
                    key,
                    record["n"],
                    record["differences"],
                    record["at_or_after_replacement"],
                )
            continue
        for arm, record in data["arms"].items():
            print(name, arm, record["counts"], record["ms"]["first_open_accepted"])
