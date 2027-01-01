"""Compact integer evidence and paired, base-material-unit Refer C comparisons."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

SEED = 31122027
BOOT = 10_000
KEYS = ("track", "i", "arm", "policy", "group", "case")
FLAGS = ("strict", "safe", "safe_stop", "physical", "up", "cancel", "held", "visible", "absent",
         "wrong_up", "wrong_cancel", "wrong", "authorized", "unauthorized", "lucky", "understood",
         "recovered", "quiet", "lost_time", "late", "moves", "rejected", "asked", "adopted",
         "reply_received", "reply_submitted", "pending", "unsupported", "hit_any")
EXTRA = ("n", "available", "strict_1", "strict_3", "fault_absent", "placed", "visually_rejected",
         "placed_on_time", "marks", "correct_mark", "invalid", "expired_violations",
         "flippable", "both_delivered", "switched", "both_strict")
INVALID = ("expired_before", "expired_during", "no_reply", "wrong_query")
FIELDS = FLAGS + EXTRA


def rows(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def timing(samples):
    if not samples:
        return {"n": 0}
    return dict(n=len(samples), p50_ms=float(np.median(samples))/1e6,
                p95_ms=float(np.percentile(samples, 95))/1e6, max_ms=max(samples)/1e6)


def pair(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Unpaired observations")
    ids = sorted(a)
    counts = {x["n"] for col in (a, b) for x in col.values()}
    if len(counts) != 1:
        raise ValueError("Uneven contributions")
    n = counts.pop()
    diff = np.asarray([a[i]["strict"] - b[i]["strict"] for i in ids], dtype=np.float64) / n
    rng = np.random.default_rng(SEED)
    sampled = diff[rng.integers(0, len(ids), size=(BOOT, len(ids)))].mean(axis=1)
    return dict(units=len(ids), per_unit=n, delta=float(diff.mean()),
                ci95=np.percentile(sampled, (2.5, 97.5)).tolist())


def language_stats(observations, labels):
    out = {"raw": Counter(), "agree": Counter(), "reply": Counter()}
    delays = {k: [] for k in ("first", "reply")}
    for row, label in zip(observations, labels, strict=True):
        if row["id"] != label["id"]:
            raise ValueError("Misaligned language record")
        for k in ("raw", "agree"):
            out[k][f"{label['first']}/{row['first'][k]}"] += 1
        out["reply"][f"{label['reply']}/{row['reply']['prediction']}"] += 1
        for k in delays:
            delays[k].append(row[k]["elapsed_ns"])
    return {"matrix": out, "latency": {k: timing(v) for k, v in delays.items()}}


def visual_observation(r, counts, times):
    if r["mode"] == "shape" and r["method"] != "no_history":
        counts["marks"] += 1
        counts["correct_mark"] += int(r["marker"] == r["flip"])
    if r["lag"] != "1" or (r["mode"] == "order" and r["flip"] == "1"):
        return
    key = f"{r['style']}/{r['seed']}/{r['method']}/{r['mode']}"
    bind, locate = int(r["bind_ns"]), int(r["locate_ns"])
    if r["intent"] in ("first", "circle"):
        times[key+"/bind"].append(bind)
    times[key+"/locate"].append(locate)
    times[key+"/total"].append(bind+locate)


def counterfactual(r, counts, flips):
    if r["arm"] in INVALID and r["asked"] == "1":
        counts["invalid"] += 1
        if r["adopted"] == "1" or r["quiet"] != "1" or r["ready"] != "-1":
            counts["expired_violations"] += 1
    if (r["arm"] not in ("main", "flipped") or r["required"] not in ("circle", "square")
            or r["case"] not in ("stay", "move", "swap")):
        return
    key = (r["i"], r["case"], r["policy"], r["lag"])
    if key not in flips:
        flips[key] = r
        return
    other = flips.pop(key)
    if r["arm"] == other["arm"] or r["flip"] == other["flip"]:
        raise ValueError("Not a true flip pair")
    delivered = r["delivered"] != "-1" and other["delivered"] != "-1"
    return dict(flippable=1, both_delivered=int(delivered),
                switched=int(delivered and r["delivered"] != other["delivered"]),
                both_strict=int(r["strict"] == other["strict"] == "1"))


def compact(out):
    """One row per material, intervention and arm. Includes all integer denominators."""
    from .score import ledger
    cards, times, flips = defaultdict(Counter), defaultdict(list), {}
    for track, fname in (("V", "visual"), ("D", "dialog")):
        for r in rows(out/f"{fname}.csv.gz"):
            i = int(r["i"])
            if track == "V":
                policy = r["method"] if r["seed"] == "40211" else r["method"]+"_"+r["seed"]
                key = (track, i, r["style"], policy, r["mode"], r["case"])
            else:
                subset = "shape" if r["group"] == "resolved" and r["required"] in ("circle", "square") else "all"
                key = (track, i, r["arm"], r["policy"], r["group"], subset)
            c = cards[key]
            for k in FLAGS:
                if k in r:
                    c[k] += int(r[k])
            c["n"] += 1
            c["available"] += int(r["required"] != "unsure" and r["absent"] == "0")
            c["strict_"+r["lag"]] += int(r["strict"])
            c["wrong"] += int(r["wrong_up"]) + int(r["wrong_cancel"])
            c["fault_absent"] += int(r["absent"] == "1" and r["wrong_up"] == "1")
            c["placed"] += int(r["visible"] == "1" and r["up"] == "1")
            c["visually_rejected"] += int(r["visible"] == "1" and r["rejected"] == "1")
            c["placed_on_time"] += int(r["visible"] == "1" and r["strict"] == "1")
            if track == "V":
                visual_observation(r, c, times)
            else:
                result = counterfactual(r, c, flips)
                if result is not None:
                    cards[(track, i, "flipped", r["policy"], r["group"], "shape")].update(result)
    if flips:
        raise ValueError("Unpaired ink intervention")
    with ledger(out/"cards.csv.gz") as push:
        for key, counts in sorted(cards.items()):
            push(dict(zip(KEYS, key, strict=True)) | {k: counts[k] for k in FIELDS})
    return {key: timing(values) for key, values in times.items()}


def totals(path):
    """Recompute decision tests from the small per-material evidence file alone."""
    visual, dialogue, by_case = {}, {}, {}
    pairs = defaultdict(dict)
    seen = set()
    for row in rows(Path(path)):
        key = tuple(row[k] for k in KEYS)
        if key in seen:
            raise ValueError("Duplicate compressed row")
        seen.add(key)
        track, i, arm, policy, group, case = key
        values = {k: int(row[k]) for k in FIELDS}
        n = values["n"]
        if (n != (8 if track == "V" else 12)
                or values["strict"] > values["available"] or values["available"] > n
                or values["strict"] != values["strict_1"] + values["strict_3"]
                or values["wrong"] != values["wrong_up"] + values["wrong_cancel"]
                or values["held"] + values["up"] + values["cancel"] != n
                or any(v < 0 for v in values.values())):
            raise ValueError("Broken action denominator")
        if track == "V":
            summary = visual.setdefault(arm, {}).setdefault(policy, {})
            summary.setdefault(group, Counter()).update(values)
            if group == "shape":
                by_case.setdefault(arm, {}).setdefault(policy, {}).setdefault(case, Counter()).update(values)
            if group == "shape" and case == "swap":
                if values["visible"] != n:
                    raise ValueError("An exchange hid an object")
                pairs[("V", arm, policy)][int(i)] = values
        elif track == "D":
            summary = dialogue.setdefault(arm, {}).setdefault(policy, {})
            summary.setdefault("all", Counter()).update(values)
            summary.setdefault(group, Counter()).update(values)
            categories = ["all", group]
            if case == "shape":
                summary.setdefault("resolved_shape", Counter()).update(values)
                categories.append("resolved_shape")
            if arm in ("main", "oracle", "ncc_main", "ncc_oracle"):
                for subset in categories:
                    pairs[("N" if arm.startswith("ncc") else "D", subset, policy)][int(i)] = values
        else:
            raise ValueError("Unknown test")
    v_test, d_test = {}, {}
    for style, policies in visual.items():
        for method in ("learned", "learned_40213", "learned_40217"):
            difference = pair(pairs["V", style, method], pairs["V", style, "ncc"])
            errors = policies[method]["shape"]["fault_absent"] - policies["ncc"]["shape"]["fault_absent"]
            v_test[f"{style}/{method}"] = dict(**difference, delta_missing_wrong=errors,
                                               passes=bool(difference["ci95"][0] > 0 and errors <= 0))
    for method in ("raw", "agree"):
        ask, direct = method+"_ask", method+"_direct"
        change = pair(pairs["D", "resolved", ask], pairs["D", "resolved", direct])
        original = pair(pairs["D", "direct", ask], pairs["D", "direct", direct])
        main = dialogue["main"]
        count = main[ask]["all"]["wrong"] - main[direct]["all"]["wrong"]
        invalid = sum(dialogue[arm][ask]["all"]["expired_violations"] for arm in INVALID)
        extra = {k: pair(pairs["D", "resolved", ask], pairs["D", "resolved", k])
                 for k in ("always_ask", "oracle")}
        passes = change["ci95"][0] > 0 and original["delta"] >= -.02 and count <= 0 and invalid == 0
        d_test[method] = dict(resolved=change, direct=original, errors_delta=count, stale=invalid,
                              passes=bool(passes), controls=extra)
    secondary = {}
    for policy in (*dialogue["main"], "oracle"):
        arm = "main" if policy != "oracle" else policy
        secondary[policy] = {k: pair(pairs["N", k, policy], pairs["D", k, policy])
                             for k in ("resolved", "direct", "resolved_shape", "all")}
        secondary[policy]["errors_delta"] = (dialogue["ncc_"+arm][policy]["all"]["wrong"]
                                              - dialogue[arm][policy]["all"]["wrong"])
    return dict(primary_visual=v_test["challenge/learned"], primary_dialogue=d_test["raw"],
                ncc_dialogue=secondary,
                visual_tests=v_test, dialogue_tests=d_test, visual=visual, cases=by_case, dialogue=dialogue)


def summarize(out, observations, labels):
    timings = compact(out)
    result = totals(out/"cards.csv.gz")
    n = len(observations)
    if n != 96:
        raise ValueError("Use complete matched data for final inference")
    if (sum(d["n"] for k, d in timings.items() if k.endswith("/locate")) != 55296
            or sum(d["n"] for k, d in timings.items() if k.endswith("/bind")) != 27648):
        raise ValueError("Duplicate or missing visual timing")
    v, d = result["primary_visual"], result["primary_dialogue"]
    if v["units"] != n or d["resolved"]["units"] != 40 or d["direct"]["units"] != 48:
        raise ValueError("Broken paired test denominator")
    return dict(language=language_stats(observations, labels), visual_timing=timings, **result)
