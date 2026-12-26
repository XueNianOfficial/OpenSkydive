"""Trace the first eligible result through observation, retrieval and localization."""

from collections import Counter
from statistics import median

from ..paired.evidence import require
from ..paired.exposure import MAX_GAP_NS, stamp_ns
from ..paired.pulse_audit import recheck
from ..relay.evaluate import percentiles
from .consumer import ROLES
from .consumption_audit import check_subscription
from .consumption_plan import design
from .report import timing
from .review import check_trial, counts, endpoints, located

MODES = ("paced", "priority")
STAGES = {"P": (), "O": ("observed",), "C": ("observed", "retrieved", "consumed")}


def correct(decision, center):
    return decision["kind"] == "open" and all(
        abs(a - b) <= 16 for a, b in zip(decision["xy"], center, strict=True)
    )


def downstream(row, sites, event, label):
    """Both the actual frame and the original source must qualify independently."""
    i = event["index"]
    role = row["role"]
    w = row["windows"][i]
    left, right = stamp_ns(w["ack"]), stamp_ns(w["until"])
    center = row["expected_centers"][w["state"]]
    obs = {o["seq"]: o for o in row["readings"]}
    pubs = {p["seq"]: p for p in row["publications"] if p["status"] == "published"}
    frames = {
        f["seq"]
        for f in row["captures"]
        if sites[f["rgb"]]["state"] == w["state"]
        and left <= stamp_ns(f["end"]) < right
        and (label == "visible" or left <= stamp_ns(f["start"]))
    }
    sources = {
        seq
        for seq in frames
        if seq in pubs
        and obs[seq]["reason"] != "cache"
        and located(obs[seq], center)
        and stamp_ns(pubs[seq]["published_at"]) + 1 < right
    }
    require(
        min(sources, default=None) == event[label + "_published"],
        "eligible source mismatch",
    )
    candidates = [
        wake
        for wake in row["subscription"]["wakes"]
        if wake["source"] in sources
        and wake["seq"] in frames
        and stamp_ns(pubs[wake["seq"]]["published_at"]) + 1 < right
    ]
    result = {}
    miss = event[label + "_publish_miss"]
    for stage in STAGES[role]:

        def at(x, stage=stage):
            if stage == "observed":
                return stamp_ns(x["observed_at"])
            if stage == "retrieved":
                return stamp_ns(x["read"]["end"])
            return stamp_ns(x["decision"]["at"])

        candidates = [
            x
            for x in candidates
            if at(x) + 1 < right
            and (stage != "consumed" or correct(x["decision"], center))
        ]
        if not candidates:
            miss = miss or "not_" + stage + "_in_time"
            result[stage] = None
        else:
            x = candidates[0]
            result[stage] = {
                "seq": x["seq"],
                "source": x["source"],
                "ns": at(x) - left,
                "published_count": x["published_count"],
            }
    result["miss"] = miss
    return result


def disagreements(row, window):
    """Diagnostic counts every completed in-window proposal, regardless of source age."""
    left, right = stamp_ns(window["ack"]), stamp_ns(window["until"])
    center = row["expected_centers"][window["state"]]
    frames = {c["seq"]: c for c in row["captures"]}
    proposals, missing, wrong = 0, 0, []
    for x in row["subscription"]["wakes"]:
        d = x["decision"]
        if not left <= stamp_ns(d["at"]) < right:
            continue
        if d["kind"] == "missing":
            missing += 1
            continue
        proposals += 1
        if not correct(d, center):
            original = frames[x["source"]]
            wrong.append(
                {
                    "seq": x["seq"],
                    "source": x["source"],
                    "kind": d["kind"],
                    "xy": d["xy"],
                    "ns": stamp_ns(d["at"]) - left,
                    "source_start_ns": stamp_ns(original["start"]) - left,
                    "source_end_ns": stamp_ns(original["end"]) - left,
                }
            )
    return {"proposals": proposals, "missing": missing, "wrong": wrong}


def score_trial(row, sites):
    check_trial(row)
    check_subscription(row)
    # Preserve the historical single-site template choice for the original
    # labels. Only the independent two-site result feeds the new endpoints.
    original = recheck(
        row,
        {
            key: int(item["site_l1_sums"][0][1] < item["site_l1_sums"][0][0])
            for key, item in sites.items()
        },
    )
    events = endpoints(row, sites)
    for event, prior, window in zip(events, original, row["windows"], strict=True):
        event.update(
            busy=prior["busy"],
            legacy={
                k: prior[k]
                for k in ("strict", "visible", "strict_published", "visible_published")
            },
        )
        for label in ("strict", "visible"):
            event[label + "_downstream"] = downstream(row, sites, event, label)
        if row["role"] == "C":
            event["routes"] = disagreements(row, window)
    return events


def latency_ns(e, label, stage):
    if stage == "published":
        return e[label + "_publish_ns"]
    hit = e[label + "_downstream"][stage]
    return None if hit is None else hit["ns"]


def performance(rows, events):
    role = rows[0]["role"]
    notices = [n for r in rows for n in r["subscription"]["notifications"]]
    wakes = [w for r in rows for w in r["subscription"]["wakes"]]
    reader = [x for r in rows for x in r["timings"]["reader"]]
    source = [o for r in rows for o in r["readings"] if o["reason"] != "cache"]
    decodes = [r["decoding"][0] for r in rows]
    lags = []
    for r in rows:
        pubs = {p["seq"]: p for p in r["publications"]}
        lags.extend(
            stamp_ns(w["observed_at"]) - stamp_ns(pubs[w["seq"]]["published_at"])
            for w in r["subscription"]["wakes"]
        )
    result = {
        **counts(rows),
        "windows": len(events),
        "busy": sum(e["busy"] for e in events),
        "exposure_p50_p95_ms": percentiles([e["exposure_ns"] / 1e6 for e in events]),
        "notifications": len(notices),
        "coalesced": sum(n["coalesced"] for n in notices),
        "skipped": sum(len(w["skipped"]) for w in wakes),
        "tail": sum(len(r["subscription"]["tail"]) for r in rows),
        "wakes": len(wakes),
        "publication_to_wake": timing(lags),
        "reader_cuda": timing([stamp_ns(x["cuda_ms"]) for x in reader]),
        "reader_host": timing(
            [stamp_ns(o["end"]) - stamp_ns(o["start"]) for o in source]
        ),
        "capture_to_prediction": timing(
            [stamp_ns(o["end"]) - stamp_ns(o["source_start"]) for o in source]
        ),
        "capture_to_publish": timing(
            [
                stamp_ns(p["published_at"]) - stamp_ns(o["source_start"])
                for r in rows
                for o, p in zip(r["readings"], r["publications"], strict=True)
                if o["reason"] != "cache" and p["status"] == "published"
            ]
        ),
        "first_goal": timing(
            [stamp_ns(d["published"][0][0]) - stamp_ns(d["start"]) for d in decodes]
        ),
        "full_decode": timing(
            [stamp_ns(d["end"]) - stamp_ns(d["start"]) for d in decodes]
        ),
        "raw_tokens": sum(d["tokens"] for d in decodes),
        "producer": {
            k: sum(r["producer"][k] for r in rows) for k in rows[0]["producer"]
        },
        "legacy": {
            k: sum(e["legacy"][k] is not None for e in events)
            for k in events[0]["legacy"]
        },
    }
    if role == "C":
        result.update(
            reads=len(wakes),
            from_cache=sum(w["read"]["cached"] for w in wakes),
            read_duration=timing(
                [
                    stamp_ns(w["read"]["end"]) - stamp_ns(w["read"]["start"])
                    for w in wakes
                ]
            ),
            read_to_decision=timing(
                [
                    stamp_ns(w["decision"]["at"]) - stamp_ns(w["read"]["end"])
                    for w in wakes
                ]
            ),
            proposal_kinds=dict(Counter(w["decision"]["kind"] for w in wakes)),
            in_window_proposals=sum(e["routes"]["proposals"] for e in events),
            in_window_missing=sum(e["routes"]["missing"] for e in events),
            in_window_wrong=sum(len(e["routes"]["wrong"]) for e in events),
            windows_with_wrong=sum(bool(e["routes"]["wrong"]) for e in events),
        )
    for label in ("strict", "visible"):
        result[label] = {
            "completed": sum(e[label] is not None for e in events),
            **{
                stage: timing([latency_ns(e, label, stage) for e in events])
                for stage in ("published", *STAGES[role])
            },
            "miss": dict(
                Counter(m for e in events if (m := e[label + "_downstream"]["miss"]))
            ),
        }
    return result


def contrast(pairs, stage):
    durations = [
        (latency_ns(a, "strict", stage), latency_ns(b, "strict", stage))
        for _, a, b in pairs
    ]
    cells = Counter((a is not None, b is not None) for a, b in durations)
    diff = [b - a for a, b in durations if a is not None and b is not None]
    fast = Counter(
        (a is not None and a < 30_000_000, b is not None and b < 30_000_000)
        for a, b in durations
    )

    def table(counter):
        return {
            "both": counter[True, True],
            "left_only": counter[True, False],
            "right_only": counter[False, True],
            "neither": counter[False, False],
            "net": counter[False, True] - counter[True, False],
        }

    return {
        "pairs": len(pairs),
        "both_busy": sum(a["busy"] and b["busy"] for _, a, b in pairs),
        "hits": table(cells),
        "under_30_ms": table(fast),
        "both_measured": len(diff),
        "median_right_minus_left_ms": median(diff) / 1e6 if diff else None,
    }


def paired(left, right, stage):
    require(
        len(left) == len(right) == 48 and left.keys() == right.keys(),
        "unpaired stimulus",
    )
    pairs = [(k, a, right[k]) for k, a in left.items()]
    matches = [
        t for t in pairs if abs(t[1]["exposure_ns"] - t[2]["exposure_ns"]) <= MAX_GAP_NS
    ]
    return {
        "all": contrast(pairs, stage),
        "matched": contrast(matches, stage),
        "by_seed": {
            str(seed): contrast([p for p in pairs if p[0][0] == seed], stage)
            for seed in sorted({k[0] for k in left})
        },
        "by_order": {
            name: contrast([p for p in pairs if p[0][1] == idx], stage)
            for idx, name in enumerate(("AB", "BA"))
        },
        "excluded": [
            {"key": list(k), "gap_ns": b["exposure_ns"] - a["exposure_ns"]}
            for k, a, b in pairs
            if abs(b["exposure_ns"] - a["exposure_ns"]) > MAX_GAP_NS
        ],
    }


def followup(primary, paced, priority):
    layouts = sum(s["hits"]["net"] > 0 for s in primary["by_seed"].values())
    net = primary["all"]["hits"]["net"]
    wrong = priority["in_window_wrong"] - paced["in_window_wrong"]
    return {
        "net_hits": net,
        "layouts_gaining": layouts,
        "net_wrong_proposals": wrong,
        "prioritize_priority": net > 0 and layouts >= 2 and wrong <= 0,
    }


def analyze(rows, pixels):
    require(len(rows) == len(design()), "incomplete series")
    trials = {}
    for r, item in zip(rows, design(), strict=True):
        require(
            all(r[k] == v and type(r[k]) is type(v) for k, v in item.items()),
            "wrong pulse order",
        )
        trials[r["run"]] = score_trial(r, pixels[str(r["seed"])])
    groups = {}
    comparisons = {}
    for duration in (40, 75):
        indices = {}
        for role in ROLES:
            for mode in MODES:
                selected = [
                    r
                    for r in rows
                    if (r["duration_ms"], r["role"], r["mode"])
                    == (duration, role, mode)
                ]
                subset = {
                    (r["seed"], r["pair"], e["index"]): e
                    for r in selected
                    for e in trials[r["run"]]
                }
                require(
                    len(selected) == 6 and len(subset) == 48,
                    "missing or repeated windows",
                )
                indices[role, mode] = subset
                groups[f"{role}-{mode}-{duration}"] = performance(
                    selected, list(subset.values())
                )
        comparisons[str(duration)] = {
            **{
                f"{role}-priority-minus-paced-{stage}": paired(
                    indices[role, "paced"], indices[role, "priority"], stage
                )
                for role in ROLES
                for stage in ("published", *STAGES[role])
            },
            **{
                f"{mode}-{y}-minus-{x}-published": paired(
                    indices[x, mode], indices[y, mode], "published"
                )
                for mode in MODES
                for x, y in (("P", "O"), ("O", "C"), ("P", "C"))
            },
        }
    return {
        "groups": groups,
        "pairs": comparisons,
        "decision": followup(
            comparisons["40"]["C-priority-minus-paced-consumed"],
            groups["C-paced-40"],
            groups["C-priority-40"],
        ),
        "events": trials,
    }
