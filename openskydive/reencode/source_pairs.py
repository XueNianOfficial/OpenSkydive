"""Replay first proposals from two published C streams without model dependencies.

Filtering only sees actual read identities and routes. All window joins, clocks,
pixel labels and RGB comparisons belong to the offline scorer. No input dispatch.
"""

import argparse
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[2] / "research"
ARCHIVE = RESEARCH / "pulse_source_pairs.json.gz"
PINS = {
    "pulse05": "dbde203691edf781a5c071cda6732376fc9b65190ba8c21f6aa5071b0bf971b0",
    "pulse06": "11eb744d2320d807dd7876fb4f56e813451ce72a157ea1507c17d36644805784",
}
MODES = ("raw", "single", "pair")
LABELS = ("strict", "aligned_non_strict", "wrong", "absent")
LIMIT = 30_000_000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ns(ms):
    """JSON numbers enter as Decimal or int. Never round a boundary."""
    check(type(ms) in (int, Decimal), "invalid clock type")
    check(Decimal(ms).is_finite(), "invalid clock")
    numerator, denominator = ms.as_integer_ratio()
    value, remainder = divmod(numerator * 1_000_000, denominator)
    check(not remainder, "sub-nanosecond timestamp")
    return value


@dataclass(frozen=True, slots=True)
class Read:
    seq: int
    source: int
    generation: int
    cached: bool
    goal: str
    kind: str
    xy: tuple[int, int] | None


def validate_read(read: Read, cursor: int) -> None:
    check(isinstance(read, Read), "expected a Read")
    check(
        type(read.seq) is type(read.source) is int
        and 0 < read.source <= read.seq
        and cursor < read.seq,
        "invalid sequence order",
    )
    check(read.cached is (read.source != read.seq), "inconsistent cache identity")
    check(type(read.generation) is int and read.generation >= 0, "invalid generation")
    check(type(read.goal) is str and read.goal.strip(), "empty goal")
    check(type(read.kind) is str and read.kind.strip(), "empty decision kind")
    if read.kind == "open" or read.xy is not None:
        check(
            type(read.xy) is tuple
            and len(read.xy) == 2
            and type(read.xy[0]) is type(read.xy[1]) is int,
            "expected an integer coordinate pair",
        )


def filter_reads(stream):
    """Yield (delivery, retained by single, earlier support or None) for raw.

    A cached read cannot initiate or confirm a pair, including at subscription
    start. Matching caches leave the last direct read intact. The sliding pair
    can include a previous read from outside the eventual scoring window.
    """
    previous = None
    cursor = 0
    for r in stream:
        validate_read(r, cursor)
        cursor = r.seq
        if r.kind != "open" or (
            previous is not None
            and (r.generation, r.goal, r.xy)
            != (previous.generation, previous.goal, previous.xy)
        ):
            previous = None
        if r.kind == "missing":
            continue
        single = r.kind == "open" and not r.cached
        support = None
        if single:
            if previous is not None and previous.source < r.source:
                support = previous.source
            previous = r
        yield r.seq, single, support


def project(wake):
    read, route = wake["read"], wake["decision"]
    return Read(
        read["seq"],
        read["source"],
        read["generation"],
        read["cached"],
        route["goal"],
        route["kind"],
        tuple(route["xy"]) if route["xy"] is not None else None,
    )


def pixel_state(item):
    """Recheck the public two-site aggregate residuals, not private image bytes."""
    samples = 56 * 56 * 3
    sites = item["site_l1_sums"]
    check(
        len(sites) == 2
        and all(
            len(pair) == 2
            and all(type(v) is int and 0 <= v <= 255 * samples for v in pair)
            for pair in sites
        ),
        "invalid site residuals",
    )
    matches = [
        s
        for s in (0, 1)
        if all(x[s] <= 8 * samples and x[1 - s] - x[s] >= 10 * samples for x in sites)
    ]
    check(
        type(item["state"]) is int and matches == [item["state"]],
        "unknown or conflicting public pixel state",
    )
    return matches[0]


def _index(records):
    """Never silently replace an earlier receipt with the same sequence ID."""
    result = {}
    last = 0
    for r in records:
        seq = r["seq"]
        check(type(seq) is int and seq > last, "unordered or duplicate evidence")
        result[seq] = r
        last = seq
    return result


def _zero(value):
    return type(value) is int and value == 0


def timeline(row, pixels):
    """Join actual C reads to their captures, without inventing absent evidence."""
    try:
        return _timeline(row, pixels)
    except (KeyError, IndexError) as exc:
        raise ValueError(f"missing timeline evidence: {exc}") from exc


def _timeline(row, pixels):
    sub = row["subscription"]
    # Completed encodes discarded on close are not published or readable.
    pubs = [p for p in row["publications"] if p["status"] == "published"]
    by_seq = _index(pubs)
    frames = _index(row["captures"])
    readings = _index(row["readings"])
    notices = _index(sub["notifications"])
    count, cursor = sub["after_count"], sub["start_seq"]
    listener = ns(sub["listener_start"])
    stop = ns(sub["stop"])
    check(
        row["role"] == sub["role"] == "C"
        and _zero(sub["generation"])
        and ns(sub["start"])
        <= listener
        <= stop
        <= ns(sub["closing_set_at"])
        <= ns(sub["closing_at"])
        <= ns(sub["listener_end"])
        <= ns(sub["drained_at"])
        and type(count) is int
        and 0 <= count <= len(pubs)
        and type(cursor) is int
        and cursor == (pubs[count - 1]["seq"] if count else 0)
        and type(sub["last_seq"]) is type(sub["through_count"]) is int
        and sub["last_seq"] == (pubs[-1]["seq"] if pubs else 0)
        and list(notices) == [p["seq"] for p in pubs[count:]],
        "invalid subscription boundary or notifications",
    )
    previous = None
    for index, p in enumerate(pubs):
        stamp = ns(p["published_at"])
        check(
            p["closing"] is False
            and (previous is None or previous <= stamp)
            and (
                stamp <= ns(sub["start"])
                if index < count
                else ns(sub["start"]) <= stamp <= ns(notices[p["seq"]]["at"]) <= stop
            ),
            "invalid published receipt",
        )
        previous = stamp
    last_at = listener
    events = {}
    for wake in sub["wakes"]:
        read, route = wake["read"], wake["decision"]
        seq, source = wake["seq"], wake["source"]
        n = wake["published_count"]
        check(
            type(n) is type(seq) is type(read["cursor"]) is int
            and count < n <= len(pubs)
            and pubs[n - 1]["seq"] == seq
            and all(type(i) is int for i in wake["skipped"])
            and wake["skipped"] == [p["seq"] for p in pubs[count : n - 1]]
            and read["cursor"] == cursor
            and read["require_fresh"] is True,
            "read cursor or publication coverage",
        )
        validate_read(project(wake), cursor)
        a, b = frames[source], frames[seq]
        origin, delivered = readings[source], readings[seq]
        check(
            all(
                type(x["source"]) is int
                and x["source"] == source
                and _zero(x["generation"])
                for x in (wake, read, origin, delivered, by_seq[source], by_seq[seq])
            )
            and read["seq"] == seq
            and _zero(by_seq[source]["fresh_generation"])
            and _zero(by_seq[seq]["fresh_generation"])
            and origin["reason"] != "cache"
            and (delivered["reason"] == "cache") is read["cached"]
            and origin["source_start"] == delivered["source_start"] == a["start"],
            "wrong generation or original source",
        )
        # All 15,196 observed decisions are Search opens on a 960 px / 32 px grid.
        y, x = divmod(origin["cells"][0], 30)
        check(
            route["goal"] == row["goal"] == "A"
            and route["kind"] == "open"
            and route["score"] == origin["scores"][0] >= Decimal("0.5")
            and route["xy"] == [32 * x + 16, 32 * y + 16],
            "route differs from original grid",
        )
        clocks = {
            "start": ns(a["start"]),
            "end": ns(a["end"]),
            "reader_start": ns(origin["start"]),
            "reader_end": ns(origin["end"]),
            "source_pub": ns(by_seq[source]["published_at"]),
            "pub": ns(by_seq[seq]["published_at"]),
            "observed": ns(wake["observed_at"]),
            "read_start": ns(read["start"]),
            "read_end": ns(read["end"]),
            "at": ns(route["at"]),
        }
        upper = ns(pubs[n]["published_at"] if n < len(pubs) else sub["stop"])
        check(
            list(clocks.values()) == sorted(clocks.values())
            and ns(read["after"]) <= min(clocks["start"], ns(b["start"]))
            and ns(b["start"])
            <= ns(b["end"])
            <= ns(delivered["start"])
            <= ns(delivered["end"])
            <= clocks["pub"]
            and (seq == source or clocks["source_pub"] <= ns(delivered["start"]))
            and max(last_at, ns(notices[seq]["at"])) <= clocks["observed"]
            and clocks["at"] <= min(upper, stop),
            "invalid capture, publication or read clock",
        )
        events[seq] = {
            "seq": seq,
            "source": source,
            "xy": route["xy"],
            "source_state": pixels[a["rgb"]],
            "delivered_state": pixels[b["rgb"]],
            "delivery_start": ns(b["start"]),
            "delivery_end": ns(b["end"]),
            **clocks,
        }
        count, cursor, last_at = n, seq, clocks["at"]
    check(
        sub["through_count"] == len(pubs)
        and all(type(i) is int for i in sub["tail"])
        and sub["tail"] == [p["seq"] for p in pubs[count:]],
        "unaccounted subscription tail",
    )
    return events


def classify(event, left, right, state, center):
    if any(abs(x - y) > 16 for x, y in zip(event["xy"], center, strict=True)):
        return "wrong"
    # timeline established monotone original encode -> publication -> read ->
    # decision clocks, so the final strict right bound also binds those stages.
    if (
        event["source_state"] == event["delivered_state"] == state
        and min(event["start"], event["delivery_start"]) >= left
        and event["at"] + 1 < right
    ):
        return "strict"
    return "aligned_non_strict"


def score_window(events, keep, rgb, window, centers):
    left, right = ns(window["ack"]), ns(window["until"])
    state = window["state"]
    center = centers[state]
    first = dict.fromkeys(MODES)
    first_strict = None
    rows = []
    for seq, single, support in keep:
        event = events[seq]
        if not left <= event["at"] < right:
            continue
        label = classify(event, left, right, state, center)
        if first_strict is None and label == "strict":
            first_strict = seq
        eligible_modes = (True, single, support is not None)
        for mode, eligible in zip(MODES, eligible_modes, strict=True):
            if eligible and first[mode] is None:
                first[mode] = seq
        prior = None
        if support is not None:
            old = events[support]
            prior = {
                **old,
                "same_rgb": rgb[old["source"]] == rgb[event["source"]],
                "strict_here": left <= old["at"] < right
                and classify(old, left, right, state, center) == "strict",
            }
        rows.append({**event, "label": label, "support": prior})
    return {
        "ack": left,
        "until": right,
        "state": state,
        "center": center,
        "first": first,
        "first_strict": first_strict,
        "events": rows,
    }


def _windows(row):
    """Keep every first choice tied to one complete, disjoint exposure."""
    windows = row["windows"]
    check(len(windows) == 8, "incomplete request")
    previous = ns(row["subscription"]["start"])
    stop = ns(row["subscription"]["stop"])
    for w in windows:
        until = ns(w["until"])
        check(
            type(w["state"]) is int
            and w["state"] in (0, 1)
            and previous <= ns(w["begin"]) <= ns(w["ack"]) < until <= stop,
            "invalid or overlapping exposure",
        )
        previous = until
    return windows


def replay(name, row, meta):
    # Complete selections *before* using labels or inspecting any window.
    sub = row["subscription"]
    stream = tuple(map(project, sub["wakes"]))
    keep = list(filter_reads(stream))
    pixels = {k: pixel_state(v) for k, v in meta["pixels"][str(row["seed"])].items()}
    events = timeline(row, pixels)
    rgb = {f["seq"]: f["rgb"] for f in row["captures"]}
    windows = [
        score_window(events, keep, rgb, w, row["expected_centers"])
        for w in _windows(row)
    ]
    arm = row.get("arm", row["mode"])
    record = {
        "run": row["run"],
        "seed": row["seed"],
        "group": f"{name}-{arm}-{row['duration_ms']}",
        "stream": {
            "raw": len(keep),
            "single": sum(single for _, single, _ in keep),
            "pair": sum(prior is not None for _, _, prior in keep),
            "tail": len(sub["tail"]),
        },
        "windows": windows,
    }
    return record, stream


def prefix_conflicts(cases):
    """Exploratory check after scoring. Compare the full Read prefix exactly."""
    groups = defaultdict(list)
    for record, stream in cases:
        end = {r.seq: n for n, r in enumerate(stream, 1)}
        for index, w in enumerate(record["windows"], 1):
            seq = w["first"]["pair"]
            if seq is None:
                continue
            event = next(e for e in w["events"] if e["seq"] == seq)
            groups[stream[: end[seq]]].append(
                {
                    "run": record["run"],
                    "window": index,
                    "seq": seq,
                    "label": event["label"],
                }
            )
    return {
        "distinct": len(groups),
        "mixed": [
            {"prefix_length": len(prefix), "members": members}
            for prefix, members in groups.items()
            if len({x["label"] for x in members}) > 1
        ],
    }


def timely(event, left):
    return event["label"] == "strict" and 0 <= event["at"] - left < LIMIT


def count_pair(context, chosen, left, state):
    """Attribute first-pair failures to the supporting and confirming sources."""
    prior = chosen["support"]
    context["pair_same_rgb"] += prior["same_rgb"]
    context["pair_prior_at_before_ack"] += prior["at"] < left
    context["pair_both_strict"] += prior["strict_here"] and chosen["label"] == "strict"
    if chosen["label"] == "wrong":
        context["pair_wrong_opposite_source"] += chosen["source_state"] == 1 - state
        context["pair_wrong_ended_before"] += chosen["end"] < left
        context["pair_wrong_straddling"] += chosen["start"] < left <= chosen["end"]
        context["pair_wrong_prior_at_in_window"] += prior["at"] >= left


def summarize(runs):
    counts = {
        m: Counter(dict.fromkeys((*LABELS, "strict_under_30_ms"), 0)) for m in MODES
    }
    context = Counter(
        dict.fromkeys(
            (
                "pair_same_rgb",
                "pair_prior_at_before_ack",
                "pair_both_strict",
                "pair_wrong_opposite_source",
                "pair_wrong_ended_before",
                "pair_wrong_straddling",
                "pair_wrong_prior_at_in_window",
            ),
            0,
        )
    )
    transitions = Counter()
    for r in runs:
        for w in r["windows"]:
            events = {e["seq"]: e for e in w["events"]}
            left = w["ack"]
            context["windows"] += 1
            context["proposals"] += len(events)
            if w["first_strict"] is not None:
                hit = events[w["first_strict"]]
                context["any_strict"] += 1
                context["any_strict_under_30_ms"] += timely(hit, left)
            for e in events.values():
                if e["label"] == "wrong":
                    context["wrong"] += 1
                    context["wrong_opposite_source"] += (
                        e["source_state"] == 1 - w["state"]
                    )
                    context["wrong_cached"] += e["source"] != e["seq"]
                    context["wrong_ended_before"] += e["end"] < left
                    context["wrong_straddling"] += e["start"] < left <= e["end"]
            labels = {}
            for m in MODES:
                chosen = events.get(w["first"][m])
                labels[m] = chosen["label"] if chosen else "absent"
                counts[m][labels[m]] += 1
                if chosen:
                    counts[m]["strict_under_30_ms"] += timely(chosen, left)
                    if m == "pair":
                        count_pair(context, chosen, left, w["state"])
            transitions[f"{labels['single']}->{labels['pair']}"] += 1
    return {
        "requests": len(runs),
        "stream": {k: sum(r["stream"][k] for r in runs) for k in (*MODES, "tail")},
        "context": dict(context),
        "first": {k: dict(v) for k, v in counts.items()},
        "single_to_pair": dict(transitions),
    }


def load(name):
    data = (RESEARCH / "transient" / (name + ".jsonl.gz")).read_bytes()
    check(hashlib.sha256(data).hexdigest() == PINS[name], "unexpected public archive")
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
        meta = json.loads(next(f), parse_float=Decimal)
        for line in f:
            row = json.loads(line, parse_float=Decimal)
            if row["role"] == "C":
                yield replay(name, row, meta)


def study():
    cases = [case for name in PINS for case in load(name)]
    runs = [r for r, _ in cases]
    check(len({r["run"] for r in runs}) == len(runs) == 120, "invalid request set")
    groups = {
        key: summarize([r for r in runs if r["group"] == key])
        for key in sorted({r["group"] for r in runs})
    }
    return {
        "schema": "openskydive.pulse-source-pairs.v1",
        "clock": "integer_ns_from_request_origin",
        "raw_sha256": PINS,
        "post_hoc": True,
        "input_authorized": False,
        "default_changed": False,
        "total": summarize(runs),
        "groups": groups,
        "exploratory_pair_prefixes": prefix_conflicts(cases),
        "runs": runs,
    }


def canonical(report):
    return json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def verify(report, path=ARCHIVE):
    check(gzip.decompress(path.read_bytes()) == canonical(report), "replay mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create", action="store_true", help="write new archive exclusively"
    )
    args = parser.parse_args()
    report = study()
    if args.create:
        with (
            ARCHIVE.open("xb") as f,
            gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as out,
        ):
            out.write(canonical(report))
    verify(report)
    print(json.dumps({k: report[k] for k in ("total", "groups")}, indent=2))


if __name__ == "__main__":
    main()
