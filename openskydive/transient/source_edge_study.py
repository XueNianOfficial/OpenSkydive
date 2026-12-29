"""Post hoc source-edge handling diagnostics on the frozen public pulse archives.

No new model, capture, page, or action. Filters consume only the actual wake;
the independent offline scorer sees windows after filtering the full request.
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .source_edge_shadow import SourceEdgeShadow, proposal_from_wake

ARCHIVE = Path(__file__).resolve().parents[2] / "research" / "transient"
REPORT = ARCHIVE.parent / "source_edge_history.json"
PINS = {
    "pulse05": (
        "dbde203691edf781a5c071cda6732376fc9b65190ba8c21f6aa5071b0bf971b0",
        "cdd394cdd60537ac9dd243eb3f09c2d0eb635e2ade2a870ba89c93f204c49a38",
    ),
    "pulse06": (
        "11eb744d2320d807dd7876fb4f56e813451ce72a157ea1507c17d36644805784",
        "ac8a871570328258700966223dfd36c553bf5b9ea8ee4b214cdc9b00d46e9344",
    ),
}
POLICIES = ("all", "noncached", "route_change", "exploratory_source_route", "edge")
LABELS = ("absent", "wrong", "aligned_non_strict", "strict")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ns(value):
    require(type(value) in (float, int), "invalid archive timestamp")
    v = Decimal(str(value)) * 1_000_000
    require(v.is_finite() and v == int(v), "invalid archive timestamp precision")
    return int(v)


def when(wake):
    return ns(wake["decision"]["at"])


def route(wake):
    d = wake["decision"]
    return d["goal"], d["kind"], tuple(d["xy"]) if d["xy"] is not None else None


def key(wake):
    return wake["source"], wake["generation"], wake["decision"]["goal"]


def filters(wakes):
    """Retain existing controls as separate baselines; never use window truth."""
    streams = {p: [] for p in POLICIES}
    shadow = SourceEdgeShadow()
    scope = shadow.begin(1, 0, "A")
    prior_route = None
    seen_routes = {}
    for wake in wakes:
        d = wake["decision"]
        this_route = route(wake)
        changed_route = this_route != prior_route
        prior_route = this_route
        disposition = shadow.offer(proposal_from_wake(scope, wake))
        if disposition.forward:
            streams["edge"].append(wake)
        if d["kind"] == "missing":
            continue
        streams["all"].append(wake)
        if not wake["read"]["cached"]:
            streams["noncached"].append(wake)
        if changed_route:
            streams["route_change"].append(wake)
        # Historical exploratory definition: no score/taint or window labels.
        source = key(wake)
        if seen_routes.get(source) != this_route:
            streams["exploratory_source_route"].append(wake)
        seen_routes[source] = this_route
    shadow.close("archive_end")
    require(len(shadow.raw) == len(wakes), "raw wake lost")
    return streams, shadow.counts()


def label(row, window, wake, frames, pixels):
    if wake is None:
        return "absent"
    d = wake["decision"]
    center = row["expected_centers"][window["state"]]
    if (
        d["kind"] != "open"
        or len(d["xy"]) != 2
        or any(abs(a - b) > 16 for a, b in zip(d["xy"], center, strict=True))
    ):
        return "wrong"
    a, b = ns(window["ack"]), ns(window["until"])
    for seq in (wake["source"], wake["seq"]):
        f = frames[seq]
        if (
            pixels[f["rgb"]]["state"] != window["state"]
            or ns(f["start"]) < a
            or ns(f["end"]) >= b
        ):
            return "aligned_non_strict"
    return "strict" if when(wake) + 1 < b else "aligned_non_strict"


def identity(wake, left):
    return None if wake is None else (wake["seq"], wake["source"], when(wake) - left)


def bounds(stream, left, right):
    return [w for w in stream if left <= when(w) < right]


def attribute(row, streams, pixels, events, stats):
    frames = {f["seq"]: f for f in row["captures"]}
    for p, stream in streams.items():
        stats[p]["whole_stream"] += len(stream)
        stats[p]["cached_retained"] += sum(w["read"]["cached"] for w in stream)

    for w, score in zip(row["windows"], events, strict=True):
        left, right = ns(w["ack"]), ns(w["until"])
        raw = bounds(streams["all"], left, right)
        actual = next((q for q in raw if label(row, w, q, frames, pixels) == "strict"), None)
        orig_id = identity(actual, left)
        reported = score["strict_downstream"]["consumed"]
        expected = None if reported is None else (reported["seq"], reported["source"], reported["ns"])
        require(orig_id == expected, "public strict identity changed")

        for p, stream in streams.items():
            c = stats[p]
            present = bounds(stream, left, right)
            labels = [label(row, w, q, frames, pixels) for q in present]
            strict = next((q for q, kind in zip(present, labels) if kind == "strict"), None)
            first = labels[0] if labels else "absent"
            c["windows"] += 1
            c["window_proposals"] += len(present)
            c["window_wrong"] += labels.count("wrong")
            c["first_" + first] += 1
            c["first_strict_identity_changed"] += identity(strict, left) != orig_id
            if strict is not None:
                c["has_strict"] += 1
                c["strict_under_30"] += when(strict) - left < 30_000_000
                pos = next(i for i, q in enumerate(present) if q is strict)
                c["strict_with_prior_wrong"] += "wrong" in labels[:pos]
            elif actual is not None:
                c["lost_strict"] += 1

    left = ns(row["windows"][-1]["until"]) + 200_000_000
    right = left + row["duration_ms"] * 1_000_000
    require(right < ns(row["subscription"]["stop"]), "static interval unavailable")
    for p, stream in streams.items():
        stats[p]["static_segments"] += 1
        stats[p]["static_nonempty"] += bool(bounds(stream, left, right))


def plain_counts(counter):
    return {k: int(v) for k, v in sorted(counter.items())}


def run_batch(name, archived=ARCHIVE):
    raw_path = archived / (name + ".jsonl.gz")
    report_path = archived / (name + ".json")
    raw, report = raw_path.read_bytes(), report_path.read_bytes()
    require(
        (hashlib.sha256(raw).hexdigest(), hashlib.sha256(report).hexdigest()) == PINS[name],
        "unrecognized public archive bytes",
    )
    docs = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    original = json.loads(report)
    meta = docs[0]
    stats = {p: Counter() for p in POLICIES}
    ledger = Counter()
    statuses = Counter()
    runs = 0
    for row in docs[1:]:
        if row["role"] != "C":
            continue
        runs += 1
        require(len(row["windows"]) == 8, "window count changed")
        wakes = row["subscription"]["wakes"]
        streams, counts = filters(wakes)
        statuses.update(counts.pop("statuses"))
        ledger.update(counts)
        attribute(
            row, streams, meta["pixels"][str(row["seed"])], original["events"][row["run"]], stats
        )
    return {
        "C_requests": runs,
        "all_archived_requests": len(docs) - 1,
        "ledger": {**plain_counts(ledger), "statuses": plain_counts(statuses)},
        "policies": {p: plain_counts(c) for p, c in stats.items()},
    }


def combine(batches):
    ledger = Counter()
    statuses = Counter()
    stats = {p: Counter() for p in POLICIES}
    for batch in batches.values():
        vals = dict(batch["ledger"])
        statuses.update(vals.pop("statuses"))
        ledger.update(vals)
        for p, c in batch["policies"].items():
            stats[p].update(c)
    return {
        "C_requests": sum(b["C_requests"] for b in batches.values()),
        "ledger": {**plain_counts(ledger), "statuses": plain_counts(statuses)},
        "policies": {p: plain_counts(c) for p, c in stats.items()},
    }


def analyze(archived=ARCHIVE):
    batches = {name: run_batch(name, archived) for name in PINS}
    result = combine(batches)
    require(result["C_requests"] == 120, "C request denominator changed")
    require(
        (
            result["policies"]["all"]["windows"],
            result["policies"]["all"]["has_strict"],
            result["policies"]["all"]["strict_under_30"],
        ) == (960, 815, 312),
        "public strict denominator changed",
    )
    return {
        "schema": "openskydive.source_edge_shadow.v1",
        "post_hoc": True,
        "synthetic_handling_only": True,
        "no_action_authorization": True,
        "archive_pins": {name: list(pin) for name, pin in PINS.items()},
        "batches": batches,
        "combined": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = analyze()
    if args.verify:
        require(report == json.loads(REPORT.read_text(encoding="utf-8")), "source edge report changed")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()