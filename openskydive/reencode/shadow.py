"""Preregistered, read-only first-proposal diagnostics on complete live C streams."""

from bisect import bisect_right
from collections import Counter

from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..transient.consumption_score import correct
from ..transient.proposal_order import classify
from ..transient.report import timing

POLICIES = ("retain", "reject", "one_more")
LABELS = ("absent", "abstain", "late", "wrong", "aligned_non_strict", "strict")


def sequence(captures, wakes):
    """Choose once per proposal, without stimulus, goal locations or window resets.

    Returned indices identify actual reads, including missing routes between
    two valid proposals. A present but fresh page route is ineligible for
    localization and does not, by itself, justify a second read.
    """
    returns = [stamp_ns(c["end"]) for c in captures]
    current = []
    for w in wakes:
        latest = bisect_right(returns, stamp_ns(w["decision"]["at"]))
        require(0 < w["source"] <= w["seq"] <= latest, "proposal predates its pixels")
        current.append(w["source"] == w["seq"] == latest)

    def acceptable(i):
        return i < len(wakes) and current[i] and wakes[i]["decision"]["kind"] == "open"

    output = {}
    for i, wake in enumerate(wakes):
        if wake["decision"]["kind"] == "missing":
            continue
        candidate = i if current[i] else i + 1
        output[i] = {
            "retain": i,
            "reject": i if acceptable(i) else None,
            "one_more": candidate if acceptable(candidate) else None,
        }
    return output


def select(row, sites, events, ledger):
    """Only now attach outcomes to the first original proposal of each window."""
    wakes = row["subscription"]["wakes"]
    stream = sequence(row["captures"], wakes)
    repeated = {g["returned"] for g in ledger if g["repeat"]}
    records = []
    for window, e in zip(row["windows"], events, strict=True):
        left, right = map(stamp_ns, (window["ack"], window["until"]))
        center = row["expected_centers"][window["state"]]
        inside = [
            i for i in stream if left <= stamp_ns(wakes[i]["decision"]["at"]) < right
        ]
        require(len(inside) == e["routes"]["proposals"], "missing original proposal")
        first = inside[0] if inside else None
        aligned = [i for i in inside if correct(wakes[i]["decision"], center)]
        strict = e["strict_downstream"]["consumed"]
        wrong = e["routes"]["wrong"]
        require(len(aligned) + len(wrong) == len(inside), "unaccounted proposal")
        known = (
            stamp_ns(wakes[aligned[0]]["decision"]["at"]) - left if aligned else None
        )
        prior_wrong = strict is not None and any(p["ns"] < strict["ns"] for p in wrong)
        early = strict is not None and known is not None and known < strict["ns"]
        source_repeat = strict is not None and strict["source"] in repeated
        if strict is not None:
            require(
                known is not None and known <= strict["ns"], "no first correct route"
            )
        results = {}
        for name in POLICIES:
            idx = stream[first][name] if first is not None else None
            if idx is None:
                results[name] = {"label": "absent" if first is None else "abstain"}
                continue
            wake = wakes[idx]
            stamp = stamp_ns(wake["decision"]["at"])
            label = "late" if stamp >= right else classify(row, window, wake, sites)
            if label == "strict":
                require(
                    strict is not None and strict["ns"] <= stamp - left,
                    "shadow hit outside the audited stream",
                )
            results[name] = {
                "label": label,
                "seq": wake["seq"],
                "source": wake["source"],
                "ns": stamp - left,
                "second": idx != first,
            }
        records.append(
            {
                "first_aligned_ns": known,
                "first_wrong_ns": wrong[0]["ns"] if wrong else None,
                "strict_after_wrong": prior_wrong,
                "strict_after_aligned": early,
                "strict_from_repeat": source_repeat,
                "policies": results,
            }
        )
    return {
        "proposals": len(stream),
        "retained": {
            k: sum(s[k] is not None for s in stream.values()) for k in POLICIES
        },
        "windows": records,
    }


def summary(traces):
    entries = [w for trace in traces for w in trace["windows"]]
    stats = {
        "windows": len(entries),
        "whole_stream_proposals": sum(t["proposals"] for t in traces),
        "first_aligned": timing([r["first_aligned_ns"] for r in entries]),
        "first_wrong": timing([r["first_wrong_ns"] for r in entries]),
        **{
            k: sum(r[k] for r in entries)
            for k in (
                "strict_after_wrong",
                "strict_after_aligned",
                "strict_from_repeat",
            )
        },
        "repeat_after_aligned": sum(
            r["strict_from_repeat"] and r["strict_after_aligned"] for r in entries
        ),
    }
    for name in POLICIES:
        chosen = [r["policies"][name] for r in entries]
        labels = Counter(s["label"] for s in chosen)
        require(set(labels) <= set(LABELS), "unknown shadow outcome")
        stats[name] = {
            **{k: labels[k] for k in LABELS},
            "whole_stream_retained": sum(t["retained"][name] for t in traces),
            "second_retained": sum(s.get("second", False) for s in chosen),
            "strict_under_30_ms": sum(
                s["label"] == "strict" and s["ns"] < 30_000_000 for s in chosen
            ),
        }
    return stats
