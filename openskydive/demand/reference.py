"""Second computation from the original public log. No imports from the producer.

Use a direct interval join for pending reads, an endpoint sweep for elapsed
unions, and Decimal ranks for timings. Validate the per-frame, per-interval,
per-query and aggregate records against the original events in that order.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "research" / "online"
INPUT = "8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7"
LABELS = ("G8", "G12", "G16", "V8", "V12", "V16")
CAUSES = ("get", "reject", "issue", "sent", "close", "cap")
FLAGS = (
    "changed",
    "forward",
    "cache",
    "no_observation",
    "published",
    "live",
    "rejected",
    "delivered",
    "source",
    "changed_source",
    "check_source",
    "initial_source",
    "discarded",
)


def same(actual, want, field):
    if type(actual) is not type(want):
        raise ValueError(f"{field}: different types {type(actual)} and {type(want)}")
    if actual == want and type(want) not in (dict, list):
        return
    if isinstance(want, dict) and actual.keys() == want.keys():
        for k, v in want.items():
            same(actual[k], v, f"{field}.{k}")
    elif isinstance(want, list) and len(actual) == len(want):
        for j, v in enumerate(want):
            same(actual[j], v, f"{field}[{j}]")
    else:
        raise ValueError(f"{field}: {str(actual)[:140]} != {str(want)[:140]}")


def fields(row, expected, where):
    """Compare key sets; lexical ordering of G12 and G8 is not numeric order."""
    if type(row) is not dict or set(row) != set(expected):
        raise ValueError(f"{where}: missing or extra fields")


def nanos(t):
    value = Decimal(t).scaleb(6)
    if value < 0 or value != int(value):
        raise ValueError("nonintegral or negative nanoseconds")
    return int(value)


def times(items):
    series = list(items)
    values = sorted(x for x in series if x is not None)

    def q(p):
        if not values:
            return None
        r = Decimal(p) * (len(values) - 1)
        i = int(r)
        a, b = values[i], values[min(i + 1, len(values) - 1)]
        return (a + (r - i) * (b - a)).scaleb(-6)

    return {
        "n": len(series),
        "measured": len(values),
        "p50_ms": q(".5"),
        "p95_ms": q(".95"),
        "under_30_ms": sum(x < 30_000_000 for x in values),
    }


def site_labels(r, calls):
    # Identify reads from the scheduled consumer, independent of the frame labels.
    sites = {}
    for c in r["commands"]:
        if c["purpose"] in {"init_work", "init_backup", "init_active"}:
            sites[c["seq"]] = "initialization"
        if c["purpose"] == "pause":
            sites[c["seq"]] = "foreground"
    for a in r["actions"]:
        if "draft_seq" in a:
            sites[a["draft_seq"]] = "draft"
        for check in a["checks"]:
            sites[check["seq"]] = "check"
    for q in r["queries"]:
        first = r["commands"][q["first_command"]]["seq"]
        sites[first] = "query"
        if q["displaced"]:
            sites[r["actions"][q["first_action"]]["seq"]] = "displacement"
        elif q["command"] != q["first_command"]:
            sites[r["commands"][q["command"]]["seq"]] = "revision"
    same(sorted(sites), [c["seq"] for c in calls], "call identities")
    for c in calls:
        same(sites[c["seq"]] == "check", c["min_seq"] > 0, "verification call")
    return {str(k): v for k, v in sites.items()}


def evidence(r, session):
    calls = []
    for original in r["reads"]:
        c = {k: original[k] for k in ("seq", "min_seq", "source")}
        for k in ("start", "end", "after", "boundary"):
            c[k] = nanos(original[k])
        calls.append(c)
    same(session["calls"], calls, "call")
    sites = site_labels(r, calls)
    same(session["sites"], sites, "sites")
    blocked = []
    for attempt in r["rejects"]:
        at = nanos(attempt["end"])
        indices = [
            k
            for k, c in enumerate(calls)
            if c["start"] == nanos(attempt["start"])
            and c["after"] == nanos(attempt["after"])
            and c["min_seq"] == attempt["min_seq"]
            and c["start"] <= at < c["end"]
        ]
        (owner,) = indices
        blocked.append([at, owner, attempt["seq"]])
    same(session["rejects"], blocked, "blocked reads")
    actions = [
        {"kind": a["kind"], "issue": nanos(a["issue"]), "sent": nanos(a["sent"])}
        for a in r["actions"]
    ]
    same(session["actions"], actions, "actions")
    same(session["closing"], nanos(r["producer_end"]["closing_at"]), "shutdown")
    chosen = {c["source"]: sites[str(c["seq"])] for c in calls}
    refused = {entry[2] for entry in blocked}
    obs = {o["seq"]: o for o in r["readings"]}
    reader = iter(r["timings"]["cpu_reader"])
    previous = None
    frames = []
    for i, frame in enumerate(r["captures"], 1):
        same(frame["seq"], i, "original frame number")
        item = obs.get(i)
        cache = bool(item and item["reason"] == "cache")
        visible = bool(item and "published_at" in item)
        changed = i > 1 and frame["rgb"] != previous
        previous = frame["rgb"]
        description = None
        if item:
            span = None
            if not cache:
                run = next(reader)
                span = [nanos(run["start"]), nanos(run["end"])]
            description = {
                "reason": item["reason"],
                "generation": item["generation"],
                "source": item["source"],
                "signal_generation": item.get("signal_generation"),
                "published_at": nanos(item["published_at"]) if visible else None,
                "start": nanos(item["start"]),
                "end": nanos(item["end"]),
                "reader": span,
            }
        values = (
            changed,
            bool(item and not cache),
            cache,
            not item,
            visible,
            visible
            and item["generation"] == item["signal_generation"]
            and not item["signal_closing"],
            i in refused,
            str(i) in sites,
            i in chosen,
            changed and i in chosen,
            chosen.get(i) == "check",
            chosen.get(i) == "query",
            bool(item and not visible),
        )
        frames.append(
            {
                "seq": i,
                "start": nanos(frame["start"]),
                "end": nanos(frame["end"]),
                "rgb": previous,
                "observation": description,
                "flags": [k for k, value in zip(FLAGS, values, strict=True) if value],
            }
        )
    same(next(reader, None), None, "unused CPU span")
    same(session["frames"], frames, "frames")
    same(session["total"], frame_counts(frames), "totals")


def frame_counts(frames):
    counts = {k: sum(k in f["flags"] for f in frames) for k in FLAGS}
    return {"frames": len(frames), **counts}


def sweep(spans):
    """Net deltas at a shared endpoint join abutting half-open intervals."""
    edges = Counter()
    for left, right in spans:
        edges[left] += 1
        edges[right] -= 1
    depth, merged = 0, []
    for point, delta in sorted(edges.items()):
        if not depth and delta > 0:
            merged.append([point])
        if depth and depth + delta == 0:
            merged[-1].append(point)
        depth += delta
    same(depth, 0, "unfinished sweep")
    return merged


def joined(s):
    frames, calls, closing = s["frames"], s["calls"], s["closing"]
    stops = [(c["start"], "get", k) for k, c in enumerate(calls)]
    stops.extend((v[0], "reject", k) for k, v in enumerate(s["rejects"]))
    for k, a in enumerate(s["actions"]):
        stops.extend(((a["issue"], "issue", k), (a["sent"], "sent", k)))
    stops.append((closing, "close", 0))
    ties, candidates = {}, []
    for frame in frames:
        i, t = frame["seq"], frame["end"]
        tied = [
            [label, k]
            for k, c in enumerate(calls)
            for label in ("start", "end")
            if c[label] == t
        ]
        if tied:
            ties[str(i)] = tied
        active = [
            k
            for k, c in enumerate(calls)
            if c["start"] < t < c["end"]
            and frame["start"] >= c["after"]
            and c["min_seq"] < i
            and t < closing
        ]
        if active:
            (owner,) = active
            earliest = min(x[0] for x in stops if x[0] >= t)
            reasons = [[label, k] for at, label, k in stops if at == earliest]
            candidates.append((i, owner, t, earliest, reasons))
    same(s["clock_ties"], ties, "ties")
    fields(s["windows"], LABELS, "conditions")
    fields(s["coverage"], LABELS, "coverage conditions")
    for name in LABELS:
        horizon = int(name[1:])
        records, links = {}, defaultdict(list)
        for i, owner, t, earliest, reasons in candidates:
            if name[0] == "V" and calls[owner]["min_seq"] == 0:
                continue
            limit = t + horizon * 1_000_000
            u = min(limit, earliest)
            causes = list(reasons) if earliest <= limit else []
            if limit <= earliest:
                causes.append(["cap", horizon])
            seqs = [f["seq"] for f in frames if f["seq"] > i and t <= f["start"] < u]
            for n in seqs:
                links[str(n)].append(i)
            records[str(i)] = {
                "call": owner,
                "t": t,
                "u": u,
                "has_next": i != len(frames),
                "causes": causes,
                "covered": seqs,
            }
        union = sweep((v["t"], v["u"]) for v in records.values())
        duration = sum(b - a for a, b in union)
        same(
            s["windows"][name],
            {
                "marks": records,
                "covered_by": dict(links),
                "interval_union": union,
                "union_ns": duration,
            },
            name,
        )
        labels = [s["sites"][str(calls[v["call"]]["seq"])] for v in records.values()]
        endings = [[c[0] for c in v["causes"]] for v in records.values()]
        covered = [frames[int(k) - 1] for k in links]
        same(
            s["coverage"][name],
            {
                "marks": len(records),
                "with_successor": len(records) - int(str(len(frames)) in records),
                "covering": sum(bool(v["covered"]) for v in records.values()),
                "links": sum(map(len, links.values())),
                "multiple_owners": sum(len(src) >= 2 for src in links.values()),
                "ties": sum(len(x) > 1 for x in endings),
                "end_reasons": {k: sum(k in e for e in endings) for k in CAUSES},
                "sole_reason": {k: endings.count([k]) for k in CAUSES},
                "calls": dict(Counter(labels)),
                "union_ns": duration,
                "length_sum_ns": sum(v["u"] - v["t"] for v in records.values()),
                "covered": frame_counts(covered),
            },
            name + " coverage",
        )


def classification(window, anchor, entry, crossing):
    owner = window["marks"].get(str(anchor))
    triggered = owner is not None and owner["causes"] == [["get", entry]]
    links = window["covered_by"].get(str(crossing), [])
    return {
        "marked": owner is not None,
        "initial_only": triggered,
        "near_covered": bool(owner and owner["covered"]),
        "anchor_covers_cross": anchor in links,
        "any_covers_cross": len(links) > 0,
        "other_covers_cross": bool(set(links) - {anchor}),
        "match": triggered and crossing == anchor + 1 and crossing in owner["covered"],
    }


def durations(clock):
    edges = {
        "previous_return_to_query": ("previous_return", "query"),
        "previous_read_to_query": ("previous_end", "query"),
        "submit_to_query": ("submitted", "query"),
        "cross_age": ("cross_start", "query"),
        "query_to_get": ("query", "entry"),
        "cross_remaining": ("query", "cross_end"),
        "wait": ("query", "capture_start"),
        "capture": ("capture_start", "capture_end"),
        "reader": ("reader_start", "reader_end"),
        "capture_to_reader": ("capture_end", "reader_start"),
        "post_reader": ("reader_end", "prediction"),
        "publication_delay": ("prediction", "publication"),
        "publication_to_read": ("publication", "read"),
        "return_to_read": ("capture_end", "read"),
        "read_to_first_issue": ("read", "first_issue"),
        "revision_to_first_issue": ("revision", "first_issue"),
        "revision_to_accept": ("revision", "accept"),
    }
    endpoints = (
        "capture_end prediction publication read proposal ready "
        "first_issue open_issue open_return accept end"
    )
    for name in endpoints.split():
        edges["query_to_" + name] = ("query", name)
    return {
        k: None if clock[a] is None or clock[b] is None else clock[b] - clock[a]
        for k, (a, b) in edges.items()
    }


def queries(r, s):
    frames, calls = s["frames"], s["calls"]
    # Obtain targets from the work/backup slots and the declared role at query
    # time; the producer derives the role from the job and type of interruption.
    slots = [r["schedule"]["work"], r["schedule"]["backup"]]
    expected = []
    for j, q in enumerate(r["queries"]):
        job, position = divmod(j, 2)
        tr, out = r["transactions"][job], r["outcomes"][job]
        if not position and (tr["delivery"] or {}).get("result") == "committed":
            slots[0] = out["saves"][0][0]
        goal = slots[q["role"]]
        result = out["queries"][position]
        acts = r["actions"][q["first_action"] : q["action_end"]]
        same(result["opens"], [goal], "original visit")
        same(result["window"], goal, "final foreground")
        same(acts[-1]["kind"], "open", "terminal action")
        for a in acts:
            same(a["checks"][-1]["verdict"], "accept", "terminal verdict")
        for ev in result["events"]:
            same(ev["outcome"], "applied", "event outcome")
        selected = next(a for a in acts if a["kind"] == "open")
        accepted = next(c for c in selected["checks"] if c["verdict"] == "accept")
        start = nanos(q["start"])
        (entry,) = [
            k
            for k, c in enumerate(calls)
            if c["after"] == start and s["sites"][str(c["seq"])] == "query"
        ]
        initial, previous = calls[entry], calls[entry - 1]
        anchor, source = previous["source"], initial["source"]
        same(initial["seq"], q["initial_seq"], "first read")
        cross = [f for f in frames if f["start"] < start < f["end"]]
        if len(cross) > 1:
            raise ValueError("overlapping captures")
        crossing = cross[0]["seq"] if cross else None
        first = next(f["seq"] for f in frames if f["start"] >= start)
        proposal = r["commands"][q["first_command"]]
        changed = proposal["version"] != q["version"]
        more = calls[entry + 1] if changed or q["displaced"] else None
        at = frames[source - 1]
        o = at["observation"]
        request = r["requests"][proposal["version"] - 1]
        revision = r["requests"][q["version"] - 1] if changed else None
        clock = {
            "previous_return": frames[anchor - 1]["end"],
            "previous_end": previous["end"],
            "submitted": nanos(request["submitted_at"]),
            "query": start,
            "entry": initial["start"],
            "cross_start": cross[0]["start"] if cross else None,
            "cross_end": cross[0]["end"] if cross else None,
            "capture_start": at["start"],
            "capture_end": at["end"],
            "reader_start": o["reader"][0],
            "reader_end": o["reader"][1],
            "prediction": o["end"],
            "publication": o["published_at"],
            "read": initial["end"],
            "proposal": nanos(proposal["end"]),
            "revision": nanos(revision["submitted_at"]) if revision else None,
            "reread": more["end"] if more else None,
            "ready": nanos(q["ready"]),
            "first_issue": nanos(acts[0]["issue"]),
            "open_issue": nanos(selected["issue"]),
            "open_return": nanos(selected["sent"]),
            "accept": nanos(accepted["at"]),
            "end": nanos(q["end"]),
        }
        expected.append(
            {
                "job": job,
                "position": position,
                "condition": tr["condition"],
                "reread": s["sites"][str(more["seq"])] if more else "none",
                "reread_seq": more["seq"] if more else None,
                "route": [a["kind"] for a in acts],
                "target": goal,
                "correct": True,
                "timely": acts[0]["issue"] - q["start"] < 30,
                "anchor": anchor,
                "previous_seq": previous["seq"],
                "entry_index": entry,
                "delivered": initial["seq"],
                "source": source,
                "cross": crossing,
                "intervening": first - 1 - anchor,
                "skipped": source - first,
                "clock_ns": clock,
                "times_ns": durations(clock),
                "flags": {
                    name: classification(s["windows"][name], anchor, entry, crossing)
                    for name in LABELS
                },
            }
        )
    same(s["queries"], expected, "queries")


def totals(items):
    result = Counter()
    for item in items:
        for key, value in item.items():
            result[key] += int(value)
    return dict(result)


def summary(sessions, name):
    per_session = [s["coverage"][name] for s in sessions]
    out = {"sessions": len(sessions)}
    for k, value in per_session[0].items():
        items = [counts[k] for counts in per_session]
        out[k] = sum(items) if type(value) is int else totals(items)
    out["duration"] = times(
        m["u"] - m["t"] for s in sessions for m in s["windows"][name]["marks"].values()
    )
    return out


def single(items):
    if not items:
        return {"n": 0}
    stats = {
        "n": len(items),
        "timely": sum(q["timely"] for q in items),
        "correct": sum(q["correct"] for q in items),
        "cross": sum(bool(q["cross"]) for q in items),
        "adjacent_cross": sum(
            q["intervening"] == 1 and bool(q["cross"]) for q in items
        ),
        "later_cross": sum(q["intervening"] > 1 and bool(q["cross"]) for q in items),
        "more_than_one_intervening": sum(q["intervening"] >= 2 for q in items),
        "skipped": sum(q["skipped"] != 0 for q in items),
        "times": {
            name: times(q["times_ns"][name] for q in items)
            for name in items[0]["times_ns"]
        },
    }
    for name in LABELS:
        entries = [q["flags"][name] for q in items]
        counts = totals(entries)
        classes = Counter()
        for q, f in zip(items, entries, strict=True):
            kind = "next" if q["intervening"] == 1 else "later"
            if q["cross"] is None:
                kind = "absent"
            key = kind, f["marked"], f["initial_only"], f["anchor_covers_cross"]
            classes[key] += 1
        counts["intersections"] = [
            {
                "cross": key[0],
                "marked": key[1],
                "initial_only": key[2],
                "anchor_covers_cross": key[3],
                "n": n,
            }
            for key, n in sorted(classes.items())
        ]
        stats[name] = counts
    return stats


def category(h, p):
    return ("neither", "P4_only", "H_only", "both")[2 * int(h) + int(p)]


def paired(rows):
    result = {"n": len(rows)}
    for name in ("timely", *LABELS):
        counts = dict.fromkeys(("neither", "H_only", "P4_only", "both"), 0)
        for pair in rows:
            bits = [
                q["timely"] if name == "timely" else q["flags"][name]["match"]
                for q in pair
            ]
            counts[category(*bits)] += 1
        result[name] = counts
    return result


def aggregates(data, pairs):
    groups = defaultdict(list)
    for h, p in pairs:
        for q, other in zip(h["queries"], p["queries"], strict=True):
            for key in ("condition", "job", "position", "target", "route", "reread"):
                same(q[key], other[key], key)
            wave, layout = h["wave"], h["layout"]
            tags = [
                "all",
                f"wave{wave}",
                f"layout_{layout}",
                f"wave{wave}_{layout}",
                "session" + str(h["session"]),
                "switch" if q["position"] else "resume",
                "timely_" + category(q["timely"], other["timely"]),
            ]
            if q["reread"] == "none":
                tags.append("one_read")
            else:
                tags.extend(("reread", q["reread"]))
            for tag in tags:
                groups[tag].append((q, other))
    same(len(groups["all"]), 528, "pairs")
    same(data["paired"], {k: paired(xs) for k, xs in groups.items()}, "paired")
    for idx, arm in enumerate(("H", "P4")):
        sessions = [pair[idx] for pair in pairs]
        splits = {k: [p[idx] for p in cells] for k, cells in groups.items()}
        for label in ("timely", "remaining", "primary_match", "other"):
            splits[label] = []
        for q in splits["all"]:
            splits["timely" if q["timely"] else "remaining"].append(q)
            hit = q["flags"]["V12"]["match"]
            splits["primary_match" if hit else "other"].append(q)
        expected = {
            "sessions": len(sessions),
            "calls": dict(Counter(x for s in sessions for x in s["sites"].values())),
            "frames": frame_counts([f for s in sessions for f in s["frames"]]),
            "rejects": sum(len(s["rejects"]) for s in sessions),
            "ties": sum(len(s["clock_ties"]) for s in sessions),
            "coverage": {name: summary(sessions, name) for name in LABELS},
            "queries": {k: single(entries) for k, entries in splits.items()},
        }
        same(data["arms"][arm], expected, arm)


def parse(data):
    def distinct(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    def nonfinite(value):
        raise ValueError(f"nonfinite constant: {value}")

    return json.loads(
        data, parse_float=Decimal, object_pairs_hook=distinct, parse_constant=nonfinite
    )


def check(path):
    original = (FOLDER / "reader-page.jsonl.gz").read_bytes()
    same(sha256(original).hexdigest(), INPUT, "page evidence")
    output = path.read_bytes()
    pairs = defaultdict(dict)
    with (
        gzip.GzipFile(fileobj=BytesIO(original)) as page,
        gzip.GzipFile(fileobj=BytesIO(output)) as analysis,
    ):
        source = parse(next(page))
        same(len(source["waves"]), 2, "waves")
        data = parse(next(analysis))
        fields(
            data,
            (
                "format original source_sha256 protocol docs primary clock arms paired"
            ).split(),
            "header",
        )
        same(data["format"], "openskydive.capture_demand.v1", "format")
        same(data["primary"], "V12", "main contrast")
        same(data["clock"], "original_session_ns", "clock units")
        same(data["source_sha256"], INPUT, "input")
        same(data["protocol"], "aad0b73ce327b54d72e277f3b7f1c125292061b3", "protocol")
        same(data["original"], "7f50eb9832deb067872645bfc5d7372cb3ab0be2", "source")
        files = ["CAPTURE_DEMAND_PROTOCOL" + s for s in (".md", ".en.md")]
        doc_hash = {
            k: sha256((FOLDER.parent / k).read_bytes()).hexdigest() for k in files
        }
        same(data["docs"], doc_hash, "protocol texts")
        same(sorted(data["arms"]), ["H", "P4"], "arms")
        for batch in range(1, 25):
            metadata = parse(next(page))
            manifest = metadata["meta"]["manifest"]
            treatment = manifest["reader_partition"]
            same(metadata["name"], f"rpage{batch:02d}", "batch")
            same(treatment["batch"], metadata["name"], "batch assignment")
            for seat, plan in enumerate(manifest["order"]):
                original_row, result = parse(next(page)), parse(next(analysis))
                fields(
                    result,
                    (
                        "batch wave layout session run arm frames total calls sites "
                        "actions closing clock_ties rejects windows coverage queries"
                    ).split(),
                    "session",
                )
                key = treatment["wave"], plan["seed"], seat
                arm = treatment["arm"]
                same(original_row["schedule"], plan, "original schedule")
                same(result["run"], plan["run"], "session name")
                same(result["batch"], metadata["name"], "session batch")
                same(result["arm"], arm, "treatment")
                same(
                    [result[k] for k in ("wave", "layout", "session")],
                    list(key),
                    "seat",
                )
                if arm in pairs[key]:
                    raise ValueError("duplicate treatment")
                evidence(original_row, result)
                joined(result)
                queries(original_row, result)
                pairs[key][arm] = result
            next(page)  # the original numerical reference
        same(page.read(1), b"", "page EOF")
        same(analysis.read(1), b"", "result EOF")
    paired_sessions = [(pair["H"], pair["P4"]) for pair in pairs.values()]
    same(len(paired_sessions), 24, "paired sessions")
    aggregates(data, paired_sessions)
    same(
        data["paired"]["all"]["timely"],
        {"both": 47, "H_only": 88, "P4_only": 109, "neither": 284},
        "published first actions",
    )
    for arm, expected in (("H", 135), ("P4", 156)):
        group = data["arms"][arm]["queries"]["all"]
        same(group["timely"], expected, "published timely counts")
        same(group["times"]["query_to_accept"]["under_30_ms"], 0, "published accepts")
    print("source", INPUT, "result", sha256(output).hexdigest())
    print("48 sessions, 528 pairs, six conditions and frame associations checked")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "file", type=Path, nargs="?", default=FOLDER / "capture-demand.jsonl.gz"
    )
    check(cli.parse_args().file)
