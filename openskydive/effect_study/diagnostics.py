"""Post hoc checks on logged Effect scores and historical clocks, without model calls."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from struct import pack

RAW = "a0e5cfb725fd93bd4d277d70a588ff50aa09e2b122eb4d56db01a6849853972b"
PUBLIC = Path(__file__).resolve().parents[2] / "research/online/effect01.jsonl.gz"
LIMIT = 30_000_000
STATES = ("ready", "busy", "refused", "saved")

# The launcher and working window end at or above y=489. The activity bar starts
# at 510. The intervening 16-row boundary avoids cutting an image block in two.
SPLIT = 496


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evidence(path=None):
    """Read just the pinned study. Full provenance is checked by the archive command."""
    path = PUBLIC if path is None else path
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == RAW, "different study")
    with gzip.GzipFile(fileobj=BytesIO(payload), mode="rb") as source:
        header = json.loads(next(source))
        for _ in range(header["complete"]["images"]):
            next(source)
        entries = [json.loads(s) for s in source]
    require(len(entries) == header["complete"]["actions"] == 1384, "incomplete study")
    return [r["action"] for r in entries], [r["offline"] for r in entries]


def same_features(c):
    return pack("<6f", *c["features"][:6]) == pack("<6f", *c["features"][6:12])


def same_input(a, b):
    return pack("<15f", *a["features"]) == pack("<15f", *b["features"])


def margin(c):
    """Logit margin between acceptance and the strongest competing decision."""
    a, w, r = c["logits"]
    return a - max(w, r)


def change(left, right):
    rates = Counter()
    differences = []
    for a, b in zip(left, right, strict=True):
        difference = margin(b) - margin(a)
        differences.append(difference)
        rates["same_logits"] += a["logits"] == b["logits"]
        rates["same_probabilities"] += a["probabilities"] == b["probabilities"]
        rates["same_accept_probability"] += (
            a["probabilities"][0] == b["probabilities"][0]
        )
        rates["both_accept_probability_one"] += (
            a["probabilities"][0] == b["probabilities"][0] == 1.0
        )
        rates["both_accept_probability_one_different_margin"] += (
            a["probabilities"][0] == b["probabilities"][0] == 1.0 and difference != 0
        )
        rates["changed_verdict"] += a["verdict"] != b["verdict"]
        rates["increased_margin"] += difference > 0
        rates["decreased_margin"] += difference < 0
    return {
        "n": len(differences),
        **rates,
        "margin_change": {
            "min": min(differences, default=None),
            "median": median(differences) if differences else None,
            "max": max(differences, default=None),
        },
    }


def fixed_after(actions):
    """The right image is fixed. Compare only cases with unequal left features."""
    table = {k: [] for k in ("BV", "BB", "VV", "VB")}
    for _, calls in actions:
        if same_features(calls["BV"]):
            continue
        for k, records in table.items():
            records.append(calls[k])
    return {key: change(table[key[:2]], table[key[3:]]) for key in ("BV_VV", "BB_VB")}


def split_counts(actions, regions):
    counts = Counter()
    for a, d in actions:
        b, v = (regions[a[k]["rgb"]] for k in ("before", "verified"))
        same = b[0] == v[0]
        bottom = b[1] == v[1]
        require(
            (same and bottom) == (a["before"]["rgb"] == a["verified"]["rgb"]),
            "inconsistent regions",
        )
        counts["unchanged_top"] += same
        counts["unchanged_bottom"] += bottom
        counts["changed_only_below"] += same and not bottom
        counts["changed_only_below_same_features"] += (
            same and not bottom and same_input(d["BB"], d["VV"])
        )
        counts["changed_only_below_bb_accepted"] += (
            same and not bottom and d["BB"]["verdict"] == "accept"
        )
    return dict(counts)


def regions_of(rows):
    """Retain only region identities; never submit cropped images to a model."""
    from . import inputs

    result = {}
    for rgb, names in inputs.gallery(rows).items():
        frame = inputs.pixels(names[0], rgb)
        result[rgb] = (sha256(frame[:SPLIT]).digest(), sha256(frame[SPLIT:]).digest())
    return result


def summarize(actions, regions):
    counts = Counter()
    together = Counter()
    prior = Counter()
    for a, d in actions:
        same_goal = a["event"]["window"] == a["goal"]
        bb = d["BB"]["verdict"] == "accept"
        vv = d["VV"]["verdict"] == "accept"
        counts["prior_target"] += same_goal
        counts["same_features"] += same_features(d["BV"])
        counts["original_p_one"] += d["BV"]["probabilities"][0] == 1.0
        counts["bb_and_prior_target"] += same_goal and bb
        counts["bb_and_other_target"] += not same_goal and bb
        counts["vv_same_point"] += vv and d["VV"]["locate"] == [a["kind"], a["input"]]
        counts["vv_now_open"] += (
            vv and d["VV"]["locate"] is not None and d["VV"]["locate"][0] == "open"
        )
        together["/".join(d[k]["verdict"] for k in ("BB", "VV", "VB"))] += 1
        state = d["BV"]["features"][2:6]
        route = "after_page" if a["key"][-1] else "first"
        prior[
            "/".join([route, STATES[state.index(max(state))], d["BB"]["verdict"]])
        ] += 1
    out = {
        "n": len(actions),
        **counts,
        "bb_vv_vb": dict(together),
        "route_prior_state_bb": dict(prior),
        "distinct": fixed_after(actions),
    }
    if regions is not None:
        out["split"] = split_counts(actions, regions)
    return out


def during(a, calls):
    """Join each recorded signal to its own frame and its *offline* output."""
    frames = [x for x in a["images"] if a["issue"] <= x["start"] < a["sent"]]
    require(
        [x["seq"] for x in frames] == a["groups"]["during"],
        "incorrect dispatch interval",
    )
    by_seq = {c["seq"][1]: c for c in calls if c["pair"] == "BX"}
    require(
        len(by_seq) == len(a["images"]) == len(calls) - 4, "missing frame intervention"
    )
    for x in frames:
        c = by_seq[x["seq"]]
        require(c["seq"] == [a["before"]["seq"], x["seq"]], "unbound comparison")
        o = x["view"]
        returned = x["end"] - a["issue"]
        at = o["published"] if o else None
        elapsed = at - a["issue"] if at is not None else None
        require(
            returned >= 0 and (elapsed is None or returned <= elapsed),
            "misordered signal",
        )
        valid = (
            at is not None
            and not o["closing"]
            and o["signal_generation"] == o["generation"]
        )
        own = (
            o is not None
            and not o["cached"]
            and o["source"] == x["seq"]
            and o["source_rgb"] == x["rgb"]
        )
        early = elapsed is not None and elapsed < LIMIT
        accepted = c["verdict"] == "accept"
        v = x["rgb"] == a["verified"]["rgb"]
        b = x["rgb"] == a["before"]["rgb"]
        yield (
            {
                "returned_by_sent": x["end"] <= a["sent"],
                "published_by_sent": at is not None and at <= a["sent"],
                "returned_under_30": returned < LIMIT,
                "published_under_30": early,
                "published_under_30_current": early and valid,
                "published_under_30_is_B": early and b,
                "matches_V": v,
                "matches_V_returned_under_30": v and returned < LIMIT,
                "matches_V_published_under_30": v and early,
                "matches_V_cross_sent": v and a["sent"] < x["end"],
                "matches_V_stale": v and at is not None and not valid,
                "matches_V_own": v and own,
                "current_matches_B": valid and b,
                "offline_accept": accepted,
                "offline_accept_with_B": accepted and b,
                "offline_accept_current": accepted and valid,
                "offline_accept_returned_by_sent": accepted and x["end"] <= a["sent"],
                "offline_accept_published_under_30": accepted and early,
                "offline_accept_published_under_30_returned_by_sent": accepted
                and early
                and x["end"] <= a["sent"],
                "offline_accept_published_under_30_B_old_unread": accepted
                and early
                and b
                and not valid
                and o["read"] is None,
            },
            x["seq"],
        )


def timing(rows, results):
    """Frame counts, action-level unions, and identities of the two overlapping subsets."""
    counts = {}
    examples = []
    for a, output in zip(rows, results, strict=True):
        key = a["arm"] + "_" + a["kind"]
        group = counts.setdefault(key, {"frames": Counter(), "actions": Counter()})
        flags = set()
        group["actions"]["all"] += 1
        for item, seq in during(a, output["calls"]):
            group["frames"]["all"] += 1
            for label, hit in item.items():
                group["frames"][label] += hit
                group["actions"].setdefault(label, 0)
                if hit:
                    flags.add(label)
            by_sent = item["offline_accept_returned_by_sent"]
            early = item["offline_accept_published_under_30"]
            if by_sent or early:
                examples.append(
                    {
                        "identity": output["identity"],
                        "seq": seq,
                        "returned_by_sent": by_sent,
                        "published_under_30": early,
                    }
                )
        group["actions"].update(flags)
    return {"groups": counts, "offline_accept_examples": examples}


def report(rows, results, *, local=False):
    pairs = {}
    for a, out in zip(rows, results, strict=True):
        key = tuple(a["key"])
        by_arm = pairs.setdefault(key, {})
        require(
            a["arm"] not in by_arm
            and [a["batch"], a["key"][2], a["action"]] == out["identity"],
            "unmatched diagnostic",
        )
        by_arm[a["arm"]] = (
            a,
            {c["pair"]: c for c in out["calls"] if c["pair"] != "BX"},
        )
    require(all(set(p) == {"H", "P4"} for p in pairs.values()), "unpaired diagnostic")
    regions = regions_of(rows) if local else None
    strata = {
        "page": lambda a: a["kind"] == "page",
        "open_foreground": lambda a: (
            a["kind"] == "open" and a["event"]["window"] == a["goal"]
        ),
        "open_different": lambda a: (
            a["kind"] == "open" and a["event"]["window"] != a["goal"]
        ),
    }
    answer = {}
    for name, predicate in strata.items():
        selected = [pair for pair in pairs.values() if predicate(pair["H"][0])]
        require(
            all(predicate(pair["P4"][0]) for pair in selected),
            "inconsistent prior foreground",
        )
        answer[name] = {
            arm: summarize([p[arm] for p in selected], regions) for arm in ("H", "P4")
        }
        answer[name]["pairs_same_endpoints"] = sum(
            all(
                p["H"][0][k]["rgb"] == p["P4"][0][k]["rgb"]
                for k in ("before", "verified")
            )
            for p in selected
        )
        answer[name]["pairs_same_affine"] = sum(
            same_input(p["H"][1]["BV"], p["P4"][1]["BV"]) for p in selected
        )
    return answer


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--local",
        action="store_true",
        help="also compare top and bottom RGB regions on the original host",
    )
    args = cli.parse_args()
    rows, outputs = evidence()
    print(
        json.dumps(
            {
                "controls": report(rows, outputs, local=args.local),
                "during": timing(rows, outputs),
            },
            indent=2,
            allow_nan=False,
        )
    )
