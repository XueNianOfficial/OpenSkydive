"""Post hoc first-proposal diagnostics; no new inference or authorization.

Run each shadow filter once on the whole request before grouping by window.
Neither the filters nor their resets can depend on unseen stimulus boundaries.
"""

import json
from collections import Counter

from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from .consumption_score import correct

FILTERS = ("all", "noncached", "route_change")


def retain(wakes, policy):
    require(policy in FILTERS, "unknown proposal filter")
    previous = None
    for wake in wakes:
        decision = wake["decision"]
        route = (decision["goal"], decision["kind"], decision["xy"])
        changed = previous != route
        previous = route
        if decision["kind"] == "missing":
            continue
        if (
            policy == "all"
            or (policy == "noncached" and not wake["read"]["cached"])
            or (policy == "route_change" and changed)
        ):
            yield wake


def classify(row, window, wake, sites):
    """Judge the chosen proposal, including its original and delivered frames."""
    if wake is None:
        return "absent"
    state = window["state"]
    if not correct(wake["decision"], row["expected_centers"][state]):
        return "wrong"
    left, right = (stamp_ns(window[k]) for k in ("ack", "until"))
    for seq in (wake["source"], wake["seq"]):
        capture = row["captures"][seq - 1]
        if (
            sites[capture["rgb"]]["state"] != state
            or stamp_ns(capture["start"]) < left
            or stamp_ns(capture["end"]) >= right
        ):
            return "aligned_non_strict"
    if stamp_ns(wake["decision"]["at"]) + 1 >= right:
        return "aligned_non_strict"
    # Audited publication, observation and read end all precede the decision.
    # Each actual route was already checked against the original grid.
    return "strict"


def review(rows, pixels, scores):
    groups = {}
    for row in rows:
        if row["role"] != "C":
            continue
        cell = "{mode}-{duration_ms}".format(**row)
        group = groups.setdefault(cell, {k: Counter() for k in (*FILTERS, "context")})
        sites = pixels[str(row["seed"])]
        wakes = row["subscription"]["wakes"]
        streams = {k: list(retain(wakes, k)) for k in FILTERS}
        for k, stream in streams.items():
            group[k]["whole_stream"] += len(stream)
        context = group["context"]
        for w, e in zip(row["windows"], scores["events"][row["run"]], strict=True):
            left, right = (stamp_ns(w[k]) for k in ("ack", "until"))
            strict = e["strict_downstream"]["consumed"]
            wrong = e["routes"]["wrong"]
            context["windows"] += 1
            context["any_strict"] += int(strict is not None)
            context["strict_with_prior_wrong"] += int(
                strict is not None and any(p["ns"] < strict["ns"] for p in wrong)
            )
            context["strict_with_later_wrong"] += int(
                strict is not None and any(p["ns"] > strict["ns"] for p in wrong)
            )
            for p in wrong:
                frame = row["captures"][p["seq"] - 1]
                context["wrong"] += 1
                context["wrong_cached"] += int(p["source"] != p["seq"])
                context["wrong_delivery_began_before"] += int(
                    stamp_ns(frame["start"]) < left
                )
                context["wrong_delivery_ended_before"] += int(
                    stamp_ns(frame["end"]) < left
                )
                context["wrong_delivery_opposite"] += int(
                    sites[frame["rgb"]]["state"] == 1 - w["state"]
                )
            for k, stream in streams.items():
                present = [
                    q for q in stream if left <= stamp_ns(q["decision"]["at"]) < right
                ]
                chosen = present[0] if present else None
                label = classify(row, w, chosen, sites)
                group[k][label] += 1
                group[k]["in_windows"] += len(present)
                if label == "strict":
                    lag = stamp_ns(chosen["decision"]["at"]) - left
                    require(
                        strict is not None and strict["ns"] <= lag,
                        "filtered hit inconsistent with full stream",
                    )
                    group[k]["strict_under_30_ms"] += int(lag < 30_000_000)
                if k == "all":
                    require(
                        len(present) == e["routes"]["proposals"],
                        "proposal count changed",
                    )
    return {
        cell: {k: dict(v) for k, v in group.items()} for cell, group in groups.items()
    }


if __name__ == "__main__":
    from .consumption_archive import study

    meta, rows, scores = study()
    print(
        json.dumps(
            {"post_hoc": True, "shadow_filters": review(rows, meta["pixels"], scores)},
            indent=2,
        )
    )
