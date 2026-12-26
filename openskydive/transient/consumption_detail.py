"""Descriptive trace breakdowns. These never feed the preregistered decision."""

from collections import Counter, defaultdict

from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from .report import timing


def relative(frame, left):
    return [stamp_ns(frame[k]) - left for k in ("start", "end")]


def describe_window(row, event, sites):
    """Explain the first strict hit or miss, including already visible cache sources."""
    window = row["windows"][event["index"]]
    left, right = map(stamp_ns, (window["ack"], window["until"]))
    frames = {c["seq"]: c for c in row["captures"]}
    readings = {o["seq"]: o for o in row["readings"]}
    pubs = {p["seq"]: p for p in row["publications"] if p["status"] == "published"}
    wakes = {x["seq"]: x for x in row["subscription"]["wakes"]}
    expected = window["state"]
    eligible = [
        s
        for s, f in frames.items()
        if sites[f["rgb"]]["state"] == expected
        and left <= stamp_ns(f["start"]) <= stamp_ns(f["end"]) < right
    ]
    sources = [readings[s]["source"] if s in readings else None for s in eligible]
    first = event["visible_published"]
    endpoint = {"P": "published", "O": "observed", "C": "consumed"}[row["role"]]
    strict = event["strict_downstream"]
    outcome = strict["miss"]
    if outcome == "not_encoded":
        if all(s is None for s in sources):
            outcome = "not_returned"
        elif first is not None and all(s == first for s in sources):
            require(
                stamp_ns(frames[first]["start"]) < left
                and all(readings[s]["reason"] == "cache" for s in eligible),
                "crossing source expected",
            )
            outcome = "reused_crossing"
        else:
            outcome = "other_unencoded"
    record = {
        "index": event["index"],
        "eligible_captures": eligible,
        "returned_sources": sources,
        "path": outcome or "hit",
    }
    if not outcome:
        src = seq = event["strict_published"]
        if endpoint != "published":
            seq = strict[endpoint]["seq"]
            src = strict[endpoint]["source"]
        frame = frames[src]
        obs = readings[src]
        pub = pubs[src]
        marks = {
            "source_start": frame["start"],
            "source_end": frame["end"],
            "reader_start": obs["start"],
            "reader_end": obs["end"],
            "source_publication": pub["published_at"],
            "delivery_publication": pubs[seq]["published_at"],
        }
        if endpoint != "published":
            q = wakes[seq]
            marks["observed"] = q["observed_at"]
            if endpoint == "consumed":
                marks.update(
                    read_start=q["read"]["start"],
                    read_end=q["read"]["end"],
                    decision=q["decision"]["at"],
                )
        offsets = {k: stamp_ns(t) - left for k, t in marks.items()}
        milestones = list(offsets.values())
        final = (
            event["strict_publish_ns"]
            if endpoint == "published"
            else strict[endpoint]["ns"]
        )
        require(
            sorted(milestones) == milestones
            and milestones[0] >= 0
            and milestones[-1] == final
            and final + 1 < right - left,
            "noncausal first eligible endpoint",
        )
        prior = 0
        segments = {}
        for k, value in offsets.items():
            segments[k] = value - prior
            prior = value
        record.update(source=src, delivery=seq, steps_ns=segments)
    if row["role"] == "C":
        incorrect = []
        for proposal in event["routes"]["wrong"]:
            src, seq = proposal["source"], proposal["seq"]
            a, b = relative(frames[src], left)
            actual = sites[frames[src]["rgb"]]["state"]
            pixel = (
                "unknown"
                if actual is None
                else "current"
                if actual == expected
                else "opposite"
            )
            incorrect.append(
                {
                    "seq": seq,
                    "source": src,
                    "cached": seq != src,
                    "origin": "before" if b < 0 else "crossing" if a < 0 else "inside",
                    "source_pixels": pixel,
                    "capture_ns": [a, b],
                    "delivered_capture_ns": relative(frames[seq], left),
                    "decision_ns": proposal["ns"],
                }
            )
        record["wrong"] = incorrect
    return record


def summarize(rows, events, pixels):
    """All latencies are descriptive, conditional on the indicated stage."""
    details = {}
    cells = defaultdict(list)
    for row in rows:
        run = row["run"]
        details[run] = [
            describe_window(row, e, pixels[str(row["seed"])]) for e in events[run]
        ]
        cells["{role}-{mode}-{duration_ms}".format(**row)].append(row)
    groups = {}
    for name, subset in cells.items():
        windows = [w for r in subset for w in details[r["run"]]]
        errors = [p for w in windows for p in w.get("wrong", [])]
        intervals = defaultdict(list)
        for w in windows:
            for step, value in w.get("steps_ns", {}).items():
                intervals[step].append(value)
        first_prefix = [
            stamp_ns(d["prefixes"][0][0]) - stamp_ns(d["start"])
            for r in subset
            for d in r["decoding"]
            if d["prefixes"]
        ]
        group = {
            "windows": len(windows),
            "path": dict(Counter(w["path"] for w in windows)),
            "first_hit_intervals": {
                step: timing(values) for step, values in intervals.items()
            },
            "all_captures": timing(
                [
                    stamp_ns(c["end"]) - stamp_ns(c["start"])
                    for r in subset
                    for c in r["captures"]
                ]
            ),
            "first_prefix": timing(first_prefix),
            "qwen_cuda": timing(
                [stamp_ns(x["cuda_ms"]) for r in subset for x in r["timings"]["qwen"]]
            ),
        }
        if subset[0]["role"] == "C":
            group.update(
                wrong_origins=dict(Counter(p["origin"] for p in errors)),
                wrong_cached=sum(p["cached"] for p in errors),
                wrong_pixels=dict(Counter(p["source_pixels"] for p in errors)),
                wrong_decision=timing([p["decision_ns"] for p in errors]),
                hit_and_wrong=sum(
                    w["path"] == "hit" and bool(w["wrong"]) for w in windows
                ),
            )
        groups[name] = group
    return {"post_hoc": True, "groups": groups, "windows": details}
