"""Post hoc accounting for serial captures across consecutive reads; no new decisions."""

import argparse
import json
from collections import Counter, defaultdict
from statistics import median

from ..online.publication_study import fingerprint
from ..paired.evidence import require
from ..paired.exposure import stamp_ns as ns
from ..stripe_study import design
from ..stripe_study.timing import MS
from . import archive, metrics, paths, plan

LONG_CAPTURE = 100 * MS


def previous_read(row, index):
    """Which actual read immediately preceded submission of this navigation?"""
    job, position = divmod(index, 2)
    if position:
        q = row["queries"][index - 1]
        if q["first_action"] < q["action_end"]:
            return row["actions"][q["action_end"] - 1]["checks"][-1]["seq"]
        # A WAIT proposal may end the earlier query without an action.
        attempts = [
            a
            for a in row["attempts"]
            if a["kind"] == "navigate"
            and a["owner"] == q["version"]
            and a["reason"] == "ready"
            and q["start"] <= a["at"] <= q["ready"]
        ]
        require(len(attempts) == 1, "ambiguous unissued previous query")
        return attempts[0]["seq"]
    tx = row["transactions"][job]
    if tx["ordinal"] is None:
        return tx["seq"]
    save = row["actions"][tx["ordinal"]]
    if save["checks"]:
        return save["checks"][-1]["seq"]
    return save["draft_seq"]


def phase(trace, index, v):
    """Use the previous source return as a common origin for two overlapping paths."""
    row = trace.row
    q = row["queries"][index]
    first = v["reads"][0]
    start = ns(q["start"])
    cmd = row["commands"][q["first_command"]]
    submitted = ns(row["requests"][cmd["version"] - 1]["submitted_at"])
    current = first["source"]
    previous = previous_read(row, index)
    order = list(trace.reads)
    i = order.index(q["initial_seq"])
    require(i > 0 and order[i - 1] == previous, "not the immediately preceding read")
    prior = trace.reads[previous]
    last = prior["source"]
    end = trace.ends[last - 1]
    eligible = first["eligible"]
    prev_span = trace.spans[last]
    require(
        last < eligible <= current
        and end
        <= ns(prev_span["start"])
        < ns(prev_span["end"])
        <= ns(prior["end"])
        <= submitted
        <= start
        <= trace.starts[eligible - 1],
        "invalid preceding read or capture ordering",
    )
    clock = v["from_query"]
    issue = clock["first_issue"]
    stages = first["stages"]
    previous_reader = ns(prev_span["end"]) - ns(prev_span["start"])
    elapsed = start - end
    to_eligible = trace.starts[eligible - 1] - end
    skipped = trace.starts[current - 1] - trace.starts[eligible - 1]
    # The predecessor's Reader and other work ended before q.start. They overlap
    # the serial captures, so neither can be added to query latency.
    require(
        to_eligible - elapsed + skipped == stages["wait_capture"],
        "unexplained wait for a fresh source",
    )
    intervening = eligible - last - 1
    covered = sum(trace.ends[k] - trace.starts[k] for k in range(last, eligible - 1))
    require(covered <= to_eligible, "overlapping serial captures")
    pre = trace.starts[eligible - 2]
    prior_end = trace.ends[eligible - 2]
    residual = max(0, prior_end - start)
    require(
        pre < start
        and (residual > 0) == first["prior_in_flight"]
        and residual <= stages["wait_capture"],
        "inconsistent pre-query capture",
    )
    measures = {
        "previous_reader": previous_reader,
        "other_before_start": elapsed - previous_reader,
        "previous_read_to_query": start - ns(prior["end"]),
        "submit_to_query": start - submitted,
        "previous_return_to_query": elapsed,
        "previous_return_to_eligible": to_eligible,
        "intervening_capture": covered,
        "serial_gaps": to_eligible - covered,
        "last_capture_age": start - pre,
        "last_capture_remaining": residual,
        "skipped_duration": skipped,
        "wait": stages["wait_capture"],
        "capture": stages["capture"],
        "reader": stages["reader"],
        "post_capture_to_read": clock["read"] - clock["capture_end"],
        "start_to_issue": issue,
        "from_submit": None if issue is None else issue + start - submitted,
        "from_capture": None if issue is None else issue - clock["capture_start"],
        "from_previous_return": None if issue is None else elapsed + issue,
        "except_initial_reader": None if issue is None else issue - stages["reader"],
        "rest": None
        if issue is None
        else issue - clock["capture_end"] - stages["reader"],
    }
    require(
        all(v is None or v >= 0 for v in measures.values())
        and (
            issue is None
            or issue
            == to_eligible
            + skipped
            - previous_reader
            - measures["other_before_start"]
            + measures["capture"]
            + measures["reader"]
            + measures["rest"]
        ),
        "incomplete serial-capture decomposition",
    )
    return {
        "batch": v["batch"],
        "previous_seq": previous,
        "previous_source": last,
        "initial_source": current,
        "intervening": intervening,
        "in_flight": residual > 0,
        "times": measures,
    }


def phases(batches, table):
    traces = {
        (batch, row["run"]): paths.Path(row)
        for batch, (_, rows, _) in batches.items()
        for row in rows
    }
    return {
        key: tuple(
            phase(traces[v["batch"], v["run"]], 2 * v["job"] + v["position"], v)
            for v in pair
        )
        for key, pair in table.items()
    }


def slower(h, p):
    a, b = h["times"], p["times"]
    if a["start_to_issue"] is None or b["start_to_issue"] is None:
        return "missing"
    if b["reader"] >= a["reader"]:
        return "no_reader_gain"
    if b["start_to_issue"] < a["start_to_issue"]:
        return "faster"
    wait = b["wait"] - a["wait"]
    if wait >= a["reader"] - b["reader"]:
        return "wait_covers_gain"
    if wait + b["capture"] - a["capture"] >= a["reader"] - b["reader"]:
        return "wait_and_capture_cover_gain"
    return "other"


def compare(pairs):
    records = list(pairs)
    times = [(a["times"], b["times"]) for a, b in records]
    stats = {}
    for k in times[0][0]:
        xs = [(a[k], b[k]) for a, b in times]
        delta = [y - x for x, y in xs if x is not None and y is not None]
        stats[k] = {
            "H": metrics.stats(x for x, _ in xs),
            "P4": metrics.stats(y for _, y in xs),
            "paired": metrics.paired_delta(xs),
            "sum_delta_ns": sum(delta),
        }
    return {
        "n": len(records),
        "intervening_H_P4": dict(
            Counter(f"{a['intervening']}:{b['intervening']}" for a, b in records)
        ),
        "classification": dict(Counter(slower(*p) for p in records)),
        "times_ms": stats,
    }


def timing_groups(data, table):
    groups = defaultdict(list)
    for k, pair in data.items():
        a, b = table[k]
        groups["all"].append(pair)
        groups[f"wave{k[0]}"].append(pair)
        groups["resume" if k[-1] == 0 else "other_role"].append(pair)
        groups["reread" if a["reread"] else "single"].append(pair)
        hits = f"hits_{int(metrics.primary(a))}{int(metrics.primary(b))}"
        groups[hits].append(pair)
        if all(item["intervening"] == 1 for item in pair):
            groups["one_in_both"].append(pair)
        elif pair[0]["intervening"] == 2 and pair[1]["intervening"] == 1:
            groups["two_vs_one"].append(pair)
    return {k: compare(v) for k, v in groups.items()}


def context(row, seq, start, end):
    """Attach positive intersections separately from actual consumption of this source."""
    require(start < end, "empty tail interval")
    overlap = []
    for index, q in enumerate(row["queries"]):
        a, b = ns(q["start"]), ns(q["end"])
        if max(a, start) >= min(b, end):
            continue
        slices = []
        cursor = a
        for action in row["actions"][q["first_action"] : q["action_end"]]:
            kind = action["kind"]
            for label, stamp in (
                ("before_" + kind, action["issue"]),
                (kind + "_call", action["sent"]),
                (kind + "_verify", action["checks"][-1]["at"]),
            ):
                right = ns(stamp)
                require(cursor <= right <= b, "reversed action interval")
                duration = min(right, end) - max(cursor, start)
                if duration > 0:
                    slices.append([label, duration])
                cursor = right
        remaining = min(b, end) - max(cursor, start)
        if remaining > 0:
            slices.append(["query_tail", remaining])
        require(
            sum(v for _, v in slices) == min(b, end) - max(a, start),
            "lost tail interval",
        )
        overlap.append({"query": index, "slices_ns": slices})
    reads = [d["seq"] for d in row["reads"] if d["source"] == seq]
    uses = []
    for i, action in enumerate(row["actions"]):
        kind = action["kind"]
        if action["seq"] in reads:
            uses.append([i, kind, "issue"])
        if action.get("draft_seq") in reads:
            uses.append([i, kind, "draft"])
        for check in action["checks"]:
            if check["seq"] in reads:
                uses.append([i, kind, check["verdict"]])
    return {
        "used_by": reads,
        "actions": uses,
        "query_overlap": overlap,
        "commands": [c["purpose"] for c in row["commands"] if c["seq"] in reads],
    }


def slow_captures(name, position, row):
    """Include true first captures; separate them from subsequent calls in the report."""
    for f in row["captures"]:
        start, end = ns(f["start"]), ns(f["end"])
        if end - start < LONG_CAPTURE:
            continue
        seq = f["seq"]
        yield {
            "batch": name,
            "session_in_batch": position,
            "run": row["run"],
            "seq": seq,
            "source": f["rgb"],
            "start_ns": start,
            "capture_ns": end - start,
            **context(row, seq, start, end),
        }


def slow_calls(name, position, row, earlier=0):
    """Describe every long wrapper call, including adjacent capture and actual use."""
    trace = paths.Path(row)
    for ordinal, ((seq, span), workers) in enumerate(
        zip(trace.spans.items(), row["reader_stripes"], strict=True), earlier + 1
    ):
        start, end = ns(span["start"]), ns(span["end"])
        if end - start < metrics.LIMIT:
            continue
        first = [i for i, q in enumerate(row["queries"]) if q["initial_seq"] == seq]
        at = [
            i
            for i, q in enumerate(row["queries"])
            if ns(q["start"]) <= start < ns(q["end"])
        ]
        adjacent = None
        if seq < len(trace.starts):
            a, b = trace.starts[seq], trace.ends[seq]
            adjacent = {
                "capture_ns": b - a,
                "overlap_ns": max(0, min(b, end) - max(a, start)),
            }
        yield {
            "batch": name,
            "session_in_batch": position,
            "run": row["run"],
            "seq": seq,
            "call_in_batch": ordinal,
            "source": trace.rgb[seq - 1],
            "start_ns": start,
            "forward_ns": end - start,
            "model_ns": [w["model_end"] - w["model_start"] for w in workers],
            "cycles": [w["cycles"] for w in workers],
            "published": "published_at" in trace.obs[seq],
            **context(row, seq, start, end),
            "initial": first,
            "during_query": at,
            "adjacent": adjacent,
        }


def tails(batches, arm):
    rows = [
        (name, i, row)
        for name, (_, sessions, _) in batches.items()
        if plan.DESIGN[name][-1] == arm
        for i, row in enumerate(sessions, 1)
    ]
    costs = [
        w["cycles"]
        for _, _, r in rows
        for workers in r["reader_stripes"]
        for w in workers
    ]
    long = []
    previous = Counter()
    for name, pos, row in rows:
        long.extend(slow_calls(name, pos, row, previous[name]))
        previous[name] += len(row["reader_stripes"])
    captures = [item for args in rows for item in slow_captures(*args)]
    later = [item for item in captures if item["seq"] != 1]
    return {
        "forwards": len(costs),
        "cycles_median": median(costs),
        "long_calls": len(long),
        "used": sum(bool(v["used_by"]) for v in long),
        "initial": sum(bool(v["initial"]) for v in long),
        "cases": long,
        "long_captures": {
            "threshold_ns": LONG_CAPTURE,
            "first": len(captures) - len(later),
            "later": len(later),
            "later_used": sum(bool(v["used_by"]) for v in later),
            "later_overlaps_query": sum(bool(v["query_overlap"]) for v in later),
            "cases": captures,
        },
    }


def report(batches):
    table = metrics.navigations(batches)
    data = phases(batches, table)
    keys = {
        f["rgb"] for _, rows, _ in batches.values() for r in rows for f in r["captures"]
    }
    return {
        "archive": archive.RAW_SHA,
        "rgb": len(keys),
        "same_as_offline_set": fingerprint(sorted(keys)) == design.KEYS,
        "serial_captures": timing_groups(data, table),
        "tails": {k: tails(batches, k) for k in plan.ARMS},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full", action="store_true")
    full = cli.parse_args().full
    batches, _ = archive.study()
    result = report(batches)
    if not full:
        for group in result["serial_captures"].values():
            group["paired_medians_ms"] = {
                k: t["paired"]["median_ms"] for k, t in group.pop("times_ms").items()
            }
    print(json.dumps(result, indent=2, allow_nan=False))
