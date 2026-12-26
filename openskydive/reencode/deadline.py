"""Post hoc decomposition of the 30 ms deadline on recorded pulse06 streams.

No counterfactual timing. A frame without enough time for a real Reader call
still counts at the capture stage. The first evidence at each stage may differ.
"""

import json
from collections import Counter

from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..transient.report import timing
from ..transient.review import located
from . import plan

LIMIT = 30_000_000
STAGES = (
    "capture",
    "reader_start",
    "prediction",
    "correct_prediction",
    "published",
    "observed",
    "retrieved",
    "consumed",
)


def first_delays(r, sites, index, result):
    """Earliest observed instant satisfying each progressively stricter condition."""
    w = r["windows"][index]
    left, end = map(stamp_ns, (w["ack"], w["until"]))
    require(end - left > LIMIT + 1, "30 ms would outlast the scored window")
    positions = r["expected_centers"][w["state"]]
    frames = {
        f["seq"]: f
        for f in r["captures"]
        if left <= stamp_ns(f["start"]) <= stamp_ns(f["end"]) < end
        and sites[f["rgb"]]["state"] == w["state"]
    }
    real = [o for o in r["readings"] if o["reason"] != "cache" and o["seq"] in frames]

    def first(values):
        return min((stamp_ns(x) - left for x in values), default=None)

    d = {
        "capture": first(f["end"] for f in frames.values()),
        "reader_start": first(o["start"] for o in real),
        "prediction": first(o["end"] for o in real),
        "correct_prediction": first(o["end"] for o in real if located(o, positions)),
        "published": result["strict_publish_ns"],
        **{
            stage: h["ns"] if (h := result["strict_downstream"][stage]) else None
            for stage in ("observed", "retrieved", "consumed")
        },
    }
    require(
        result["index"] == index and tuple(d) == STAGES, "mismatched window or stages"
    )
    lags = [float("inf") if t is None else t for t in d.values()]
    require(0 <= lags[0] and lags == sorted(lags), "reversed stage order")
    return d


def second_source(r, index, diagnostic):
    """Trace a retained immediate successor back to its source capture clock."""
    w = r["windows"][index]
    choice = diagnostic["policies"]["one_more"]
    if not choice.get("second"):
        return None
    initial = diagnostic["policies"]["retain"]
    selected = choice["source"]
    require(choice["seq"] == selected, "cached successor")
    wakes = r["subscription"]["wakes"]
    i = next(i for i, q in enumerate(wakes) if q["seq"] == initial["seq"])
    q = wakes[i + 1]
    require(q["source"] == q["seq"] == selected, "filtered past an intervening read")
    a = stamp_ns(w["ack"]) + initial["ns"]
    b = stamp_ns(w["ack"]) + choice["ns"]
    require(
        a == stamp_ns(wakes[i]["decision"]["at"])
        and b == stamp_ns(q["decision"]["at"]) >= a,
        "proposal time mismatch",
    )
    f = r["captures"][selected - 1]
    start, end = stamp_ns(f["start"]), stamp_ns(f["end"])
    require(start <= end <= b, "impossible source clock")
    return {
        "label": choice["label"],
        "status": (
            "returned"
            if end <= a
            else "in_flight"
            if start < a
            else "same_instant"
            if start == a
            else "started_later"
        ),
        "start_ns": start - a,
        "end_ns": end - a,
        "delay_ns": b - a,
    }


def origins(row, sites, trace, reference):
    """Count stale pixel deliveries, repeat sources and paired gains separately."""
    frames = {f["seq"]: f for f in row["captures"]}
    repeated = {
        gate["returned"]
        for gate in row["reencode"]["entries"]
        if gate["branch"] in ("repeat", "paced")
        and frames[gate["returned"]]["rgb"] == frames[gate["entry_seq"]]["rgb"]
    }
    counts = Counter()
    for w, d, a in zip(row["windows"], trace["windows"], reference, strict=True):
        prior = a["strict_downstream"]["consumed"]
        hit = d["path"] == "hit"
        if hit:
            counts["hit_without_paired_A"] += int(prior is None)
        if d["strict_from_repeat"]:
            require(hit and d["source"] in repeated, "wrong repeated source")
            counts["repeat_without_paired_A"] += int(prior is None)
            counts["repeat_hit"] += 1
            counts["repeat_hit_under_30"] += int(sum(d["steps_ns"].values()) < LIMIT)
            first = d["first_aligned_ns"]
            counts["repeat_after_aligned_under_30"] += int(
                d["strict_after_aligned"] and first is not None and first < LIMIT
            )
        errors = d["wrong"]
        counts["multiple_errors"] += int(len(errors) > 1)
        if len(errors) == 2:
            u, v = errors
            counts["repeat_then_cache"] += int(
                u["seq"] == u["source"] == v["source"]
                and u["source"] in repeated
                and v["cached"]
            )
        for wrong in errors:
            frame = frames[wrong["seq"]]
            label = sites[frame["rgb"]]["state"]
            counts["wrong"] += 1
            counts["wrong_delivered_opposite"] += int(label == 1 - w["state"])
            counts["wrong_delivered_started_early"] += int(
                stamp_ns(frame["start"]) < stamp_ns(w["ack"])
            )
            if wrong["source"] in repeated:
                counts[
                    "wrong_repeat_cached" if wrong["cached"] else "wrong_repeat_direct"
                ] += 1
    return counts


def analyze(meta, rows, result):
    controls = {
        (r["duration_ms"], r["seed"], r["pair"]): result["events"][r["run"]]
        for r in rows
        if r["arm"] == "A"
    }
    groups = {}
    for ms in plan.DURATIONS:
        for arm in plan.ARMS:
            key = f"{arm}-{ms}"
            group = result["groups"][key]
            durations = []
            seconds = []
            provenance = Counter()
            for r in rows:
                if r["duration_ms"] != ms or r["arm"] != arm:
                    continue
                sites = meta["pixels"][str(r["seed"])]
                run = r["run"]
                provenance.update(
                    origins(
                        r,
                        sites,
                        result["diagnostic"][run],
                        controls[ms, r["seed"], r["pair"]],
                    )
                )
                for i, e in enumerate(result["events"][run]):
                    durations.append(first_delays(r, sites, i, e))
                    trace = result["diagnostic"][run]["windows"][i]
                    second = second_source(r, i, trace)
                    if second:
                        seconds.append(second)
            before = {
                k: sum(d[k] is not None and d[k] < LIMIT for d in durations)
                for k in STAGES
            }
            choices = group["shadow"]["one_more"]
            require(
                len(durations) == 96
                and len(seconds) == choices["second_retained"]
                and provenance["wrong"] == group["in_window_wrong"]
                and provenance["repeat_hit"] == group["shadow"]["strict_from_repeat"]
                and (
                    arm == "A"
                    or provenance["hit_without_paired_A"]
                    == result["pairs"][str(ms)][arm + "-A"]["all"]["hits"]["right_only"]
                )
                and all(
                    before[k] == group["strict"][k]["under_30_ms"] for k in STAGES[4:]
                ),
                "incomplete deadline or second-read accounting",
            )
            groups[key] = {
                "windows": len(durations),
                "origins": dict(provenance),
                "before_30_ms": before,
                "next_sources": dict(Counter(s["status"] for s in seconds)),
                "strict_next_sources": dict(
                    Counter(s["status"] for s in seconds if s["label"] == "strict")
                ),
                "retained_second_delay": timing([s["delay_ns"] for s in seconds]),
                "retained_outcomes": dict(Counter(s["label"] for s in seconds)),
                "first_capture_return": timing([d["capture"] for d in durations]),
            }
    return {"post_hoc": True, "source": "pulse06", "groups": groups}


if __name__ == "__main__":
    from .archive import study

    print(json.dumps(analyze(*study()), indent=2))
