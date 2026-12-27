"""Independent reconstruction by point lookup, without the event scanner or demand code.

Use direct predicates over original observations for each probe. Validate the recorded
consumer, cache and action links separately, after lookup. No timing model is fitted.
"""

from collections import Counter
from decimal import Decimal

RULES = ("E/risk", "E/all", "T/risk", "T/all")


def insist(value, message):
    if not value:
        raise ValueError(message)


def equal(want, got, where="record"):
    """Require exact array order, dictionary keys and scalar types, including nulls."""
    if type(want) is type(got):
        if type(want) is dict:
            keys = want.keys() ^ got.keys()
            if keys:
                raise ValueError(f"{where}: different keys {sorted(keys)}")
            for key in want:
                equal(want[key], got[key], f"{where}.{key}")
            return
        if type(want) is list:
            if len(want) != len(got):
                raise ValueError(f"{where}: length {len(want)} != {len(got)}")
            for i, (left, right) in enumerate(zip(want, got, strict=True)):
                equal(left, right, f"{where}[{i}]")
            return
        if want == got:
            return
    raise ValueError(f"{where}: expected {want!r}, saw {got!r}")


def ns(ms):
    insist(type(ms) in (int, Decimal), "inexact reference input")
    x = Decimal(ms)
    insist(x.is_finite() and 0 <= x < 10**9, "invalid reference time")
    insist(
        x == x.normalize() and x.normalize().as_tuple().exponent >= -6, "fractional ns"
    )
    return int(x.scaleb(6))


def at_time(seq, start, when, calls, published, closing):
    """Query only start/end, bounds, prior real publication stamps and current frame.

    The owner seen just before an exit tie can still be present. Retain this for
    diagnostics even though the probe itself must not qualify.
    """
    pending = [
        (i, lo, floor)
        for i, (begin, finish, lo, floor) in enumerate(calls)
        if begin < when <= finish
    ]
    insist(len(pending) <= 1, "simultaneous owners")
    latest = max((p for p in published if p[0] < when), default=None)
    tie = any(when in c[:2] for c in calls) or any(p[0] == when for p in published)
    owner = pending[0][0] if pending else None
    if when >= closing:
        name = "closed"
    elif tie:
        name = "tie"
    elif not pending:
        name = "idle"
    else:
        _, after, floor = pending[0]
        if seq > floor and start >= after:
            if floor == 0:
                name = "read"
            elif latest and latest[1] <= floor and latest[2] >= after:
                name = "risk"
            else:
                name = "check"
        else:
            name = "early"
    return {
        "at": when,
        "category": name,
        "call": owner,
        "prior": latest[1] if latest else None,
    }


def lookup(raw):
    """Build T/E identities directly from original clocks, before any outcome joins."""
    closed = ns(raw["producer_end"]["closing_at"])
    caps, picks = raw["captures"], raw["readings"]
    starts = {c["seq"]: ns(c["start"]) for c in caps}
    ends = {c["seq"]: ns(c["end"]) for c in caps}
    equal(list(range(1, len(caps) + 1)), list(starts), "capture numbering")
    read_bounds = [
        (ns(r["start"]), ns(r["end"]), ns(r["after"]), r["min_seq"])
        for r in raw["reads"]
    ]
    prev = 0
    for begin, finish, lo, floor in read_bounds:
        insist(
            max(prev, lo) <= begin <= finish <= closed
            and type(floor) is int
            and floor >= 0,
            "overlapping or invalid read",
        )
        prev = finish
    entry = {}
    prev = 0
    for o in picks:
        a, b = o.get("entry_seq"), o["seq"]
        insist(
            type(a) is type(b) is int
            and prev < a <= b <= len(caps)
            and "entry" in o
            and ends[a] <= ns(o["entry"]) <= ns(o["start"])
            and ends[b] <= ns(o["start"]),
            "ambiguous entry",
        )
        entry[a] = ns(o["entry"])
        prev = b
    real = [
        (ns(o["published_at"]), o["seq"], starts[o["seq"]])
        for o in picks
        if "published_at" in o and o["reason"] != "cache"
    ]
    result = {}
    for i, stamp in ends.items():
        insist(ends.get(i - 1, 0) <= starts[i] <= stamp, "overlapping captures")
        args = read_bounds, real, closed
        result[i] = {
            "T": at_time(i, starts[i], stamp, *args),
            "E": at_time(i, starts[i], entry[i], *args) if i in entry else None,
        }
    return result


def read_roles(raw, calls):
    seqs = [r["seq"] for r in calls]
    equal(sorted(set(seqs)), seqs, "read order")
    labels = {}

    def add(seq, site):
        insist(seq in seqs and seq not in labels, "ambiguous consumer")
        labels[seq] = site

    for c in raw["commands"][:3]:
        add(c["seq"], "initialization")
    for tx in raw["transactions"]:
        add(tx["seq"], "foreground")
    for q in raw["queries"]:
        i = q["initial_seq"]
        add(i, "query")
        revised = q["first_command"] != q["command"]
        if q["displaced"] or revised:
            insist(not (revised and q["displaced"]), "two reread reasons")
            same_request = [
                a["seq"]
                for a in raw["attempts"]
                if a["kind"] == "navigate"
                and a["reason"] == "ready"
                and a["owner"] == q["version"]
                and ns(q["start"]) <= ns(a["at"]) <= ns(q["ready"])
            ]
            equal(
                [seqs[seqs.index(i) + 1]],
                same_request,
                "reread did not drive navigation",
            )
            add(same_request[0], "revision" if revised else "displacement")
    for a in raw["actions"]:
        if a["kind"] == "save":
            add(a["draft_seq"], "draft")
        for c in a["checks"]:
            add(c["seq"], "check")
    equal(sorted(labels), seqs, "all reads classified")
    for rd in calls:
        insist(
            (labels[rd["seq"]] == "check") == (rd["min_seq"] > 0),
            "wrong read minimum",
        )
    return labels


def consumers(raw, old):
    insist(
        all(
            type(r[k]) is int
            for r in (*raw["reads"], *raw["rejects"])
            for k in ("min_seq", "seq", "source", "generation")
        ),
        "non-integer consumer reference",
    )
    reads = [
        {
            "seq": r["seq"],
            "source": r["source"],
            "min_seq": r["min_seq"],
            **{k: ns(r[k]) for k in ("start", "after", "boundary", "end")},
        }
        for r in raw["reads"]
    ]
    equal(reads, old["calls"], "outer calls")
    label = read_roles(raw, reads)
    equal({str(i): v for i, v in label.items()}, old["sites"], "sites")
    refused = []
    for r in raw["rejects"]:
        at = ns(r["end"])
        matching = [
            i
            for i, rd in enumerate(reads)
            if rd["start"] <= at < rd["end"]
            and rd["start"] == ns(r["start"])
            and rd["after"] == ns(r["after"])
            and rd["min_seq"] == r["min_seq"]
        ]
        insist(len(matching) == 1, "orphan or ambiguous rejection")
        refused.append([at, matching[0], r["seq"]])
    equal(refused, old["rejects"], "rejection owners")
    return reads, label, refused


def predictions(raw):
    """Reconstruct publication validity independently, including stale generations."""
    closed = raw["producer_end"]
    stop = ns(closed["closing_at"])
    insist(
        type(closed["generation"]) is int and closed["generation"] >= 0,
        "invalid final generation",
    )
    insist(ns(raw["end"]) <= stop <= ns(closed["drained_at"]), "invalid closing")
    work = iter(raw["timings"]["cpu_reader"])
    result, signals, real, discarded = {}, [], [], []
    last_gen = 0
    for o in raw["readings"]:
        i, src = o["seq"], o["source"]
        insist(
            type(src) is type(o["generation"]) is int,
            "non-integer source or generation",
        )
        insist(not signals or signals[-1][0] <= ns(o["entry"]), "overlapping encoding")
        start, end = ns(o["start"]), ns(o["end"])
        insist(start <= end, "negative encode duration")
        span = None
        if o["reason"] != "cache":
            chunk = next(work, None)
            insist(type(chunk) is dict, "missing CPU span")
            span = [ns(chunk["start"]), ns(chunk["end"])]
            insist(start <= span[0] < span[1] <= end, "misplaced Reader span")
            real.append(i)
        insist(
            real
            and real[-1] == src <= i
            and ns(o["source_start"]) == ns(raw["captures"][src - 1]["start"])
            and (i != src) == (o["reason"] == "cache")
            and -1 <= o["generation"] <= closed["generation"],
            "wrong source",
        )
        if src != i:
            equal(result[src]["generation"], o["generation"], "cache generation")
        pub = None
        if "published_at" in o:
            pub = ns(o["published_at"])
            current = o["signal_generation"]
            insist(
                type(current) is int
                and o["signal_closing"] is False
                and end <= pub <= stop
                and max(last_gen, o["generation"]) <= current <= closed["generation"],
                "bad signal",
            )
            last_gen = current
            signals.append((pub, i))
        else:
            insist(
                not {"signal_generation", "signal_closing"}.intersection(o)
                and start <= stop <= end <= ns(closed["drained_at"])
                and i == src == raw["readings"][-1]["seq"],
                "undocumented missing publication",
            )
            discarded.append(i)
        result[i] = {
            "start": start,
            "end": end,
            "generation": o["generation"],
            "source": src,
            "reason": o["reason"],
            "published_at": pub,
            "signal_generation": o.get("signal_generation"),
            "reader": span,
        }
    insist(not list(work), "extra CPU span")
    equal(discarded, closed["unpublished"], "unpublished IDs")
    equal(signals[-1][1] if signals else 0, closed["latest"], "last publication")
    for blocked in (True, False):
        for rd in raw["rejects" if blocked else "reads"]:
            at, i, src = ns(rd["end"]), rd["seq"], rd["source"]
            latest = max((p for p in signals if p[0] <= at), default=(None, None))
            equal(i, latest[1], "prediction at read or rejection")
            insist(
                result[i]["source"] == src
                and result[src]["reader"] is not None
                and result[src]["published_at"] is not None
                and result[src]["signal_generation"]
                == result[i]["signal_generation"]
                == result[i]["generation"]
                == rd["generation"]
                and ns(rd["after"])
                <= ns(rd["boundary"])
                <= ns(raw["captures"][src - 1]["start"])
                and (src <= rd["min_seq"]) == blocked
                and rd["min_seq"] < i
                and at <= stop,
                "invalid consumer evidence",
            )
    return result


def frame_rows(raw, old, tags, calls, labels, refusals):
    preds = predictions(raw)
    used = {c["source"]: k for k, c in enumerate(calls)}
    blocked = {i: k for _, k, i in refusals}
    entry = {o["entry_seq"]: o["seq"] for o in raw["readings"]}
    original = {v: k for k, v in entry.items()}
    insist(
        len(used) == len(calls)
        and len(blocked) == len(refusals)
        and all(r["seq"] == r["source"] for r in calls),
        "repeated, ambiguous or cached read",
    )
    counts, previous = Counter(), None
    result = []
    for cap, saved in zip(raw["captures"], old["frames"], strict=True):
        i = cap["seq"]
        o = preds.get(i)
        shown = o is not None and o["published_at"] is not None
        live = shown and o["generation"] == o["signal_generation"]
        changed = i > 1 and cap["rgb"] != previous
        previous = cap["rgb"]
        flags = {
            "changed": changed,
            "forward": o is not None and o["reader"] is not None,
            "cache": o is not None and o["source"] < i,
            "no_observation": i not in original,
            "published": shown,
            "live": live,
            "rejected": i in blocked,
            "delivered": i in labels,
            "source": i in used,
            "changed_source": i in used and changed,
            "check_source": labels.get(i) == "check",
            "initial_source": labels.get(i) == "query",
            "discarded": i in original and not shown,
        }
        counts.update({k: int(v) for k, v in flags.items()})
        actual = {
            "seq": i,
            "start": ns(cap["start"]),
            "observation": o,
            "flags": [k for k in flags if flags[k]],
        }
        equal(
            {**actual, "end": ns(cap["end"]), "rgb": cap["rgb"]},
            saved,
            f"original frame {i}",
        )
        insist(
            (i not in used or live and flags["forward"])
            and (i not in blocked or live and flags["cache"]),
            "ineligible read or rejection",
        )
        result.append(
            {
                **actual,
                **tags[i],
                "entry": original.get(i),
                "encoded": entry.get(i),
                "site": labels.get(i),
                "source_call": used.get(i),
                "rejected_by": blocked.get(i),
            }
        )
    equal({"frames": len(result), **counts}, old["total"], "prior totals")
    return result


def classify(tag, call, rule):
    if tag is None:
        return "no_entry"
    name = tag["category"]
    if name in ("check", "risk") and (rule.endswith("all") or name == "risk"):
        return "hit" if tag["call"] == call else "different_call"
    return name


def rejection_rows(frames, calls, attempts):
    for at, k, seq in attempts:
        rd, f = calls[k], frames[seq - 1]
        obs = f["observation"]
        src = obs["source"]
        origin = frames[src - 1]
        insist(
            src <= rd["min_seq"] < seq < rd["source"]
            and rd["after"] <= origin["start"]
            and origin["observation"]["published_at"] <= obs["published_at"] <= at
            and f["rejected_by"] == k,
            "invalid rejected source or owner",
        )
        findings = {r: classify(f[r[0]], k, r) for r in RULES}
        yield {
            "call": k,
            "seq": seq,
            "at": at,
            "cached_source": src,
            "prior_publication": origin["observation"]["published_at"],
            "published": obs["published_at"],
            "outcome": findings,
            "mark_to_rejection": {
                rule: at - f[rule[0]]["at"] if name == "hit" else None
                for rule, name in findings.items()
            },
            "next_start": frames[seq]["start"] if seq < len(frames) else None,
            "next_end": frames[seq]["T"]["at"] if seq < len(frames) else None,
            "read_source": rd["source"],
            "to_read": rd["end"] - at,
        }


def evidence(rd, frames):
    """Enumerate the actual eligible frames, not offsets into sorted clock arrays."""
    eligible = [
        f for f in frames if f["seq"] > rd["min_seq"] and f["start"] >= rd["after"]
    ]
    later = [f for f in eligible if f["T"]["at"] > rd["start"]]
    available = [f for f in eligible if f["T"]["at"] <= rd["end"]]
    published = [
        (f["observation"]["published_at"], f["seq"])
        for f in available
        if f["observation"]
        and f["observation"]["published_at"] is not None
        and f["observation"]["published_at"] <= rd["end"]
        and f["observation"]["generation"] == f["observation"]["signal_generation"]
        and f["observation"]["source"] == f["seq"]
        and f["observation"]["reader"] is not None
    ]
    insist(any(i == rd["source"] for _, i in published), "unavailable check source")
    when, seq = min(published)
    return {
        "first": eligible[0]["seq"],
        "first_later": later[0]["seq"] if later else None,
        "later_during_call": any(f["T"]["at"] <= rd["end"] for f in later),
        "available_before": sum(f["T"]["at"] < rd["start"] for f in eligible),
        "at_entry": sum(f["T"]["at"] == rd["start"] for f in eligible),
        "eligible_returns": len(available),
        "skipped": sum(f["seq"] < rd["source"] for f in eligible),
        "first_live": seq,
        "publication": when,
    }


def action_rows(raw, old, frames, reads, refused):
    by_action = [
        k for k, c in enumerate(reads) if old["sites"][str(c["seq"])] == "check"
    ]
    pos, last = 0, 0
    for index, (a, saved) in enumerate(
        zip(raw["actions"], old["actions"], strict=True)
    ):
        kind, issue, sent = a["kind"], ns(a["issue"]), ns(a["sent"])
        base = {"kind": kind, "issue": issue, "sent": sent}
        equal(base, saved, "action")
        insist(last <= issue <= sent, "overlapping actions")
        last = sent
        first = a["draft_seq"] if kind == "save" else a["seq"]
        baseline = [r for r in reads if r["source"] == first]
        equal(1, len(baseline), "missing pre-check image")
        if kind == "save":
            equal("draft", old["sites"][str(first)], "baseline role")
            insist(
                issue <= baseline[0]["start"] and baseline[0]["end"] <= sent,
                "draft outside dispatch",
            )
        else:
            insist(baseline[0]["end"] <= issue, "pre-action read was late")
        checks = []
        for j, item in enumerate(a["checks"]):
            k = by_action[pos]
            pos += 1
            rd = reads[k]
            at = ns(item["at"])
            insist(
                type(item["seq"]) is type(first) is int
                and rd["min_seq"] == (checks[-1]["source"] if j else first)
                and rd["after"] == sent
                and rd["seq"] == item["seq"]
                and last <= rd["start"] <= rd["end"] <= at
                and item["verdict"] in ("accept", "retry", "wait")
                and (item["verdict"] == "wait") == (j < len(a["checks"]) - 1),
                "check frame or clock mismatch",
            )
            last = at
            checks.append(
                {
                    "at": at,
                    "call": k,
                    "source": item["seq"],
                    "marked": {
                        rule: [
                            f["seq"]
                            for f in frames
                            if classify(f[rule[0]], k, rule) == "hit"
                        ]
                        for rule in RULES
                    },
                    "entry_to_read": rd["end"] - rd["start"],
                    "rejections": [i for i, r in enumerate(refused) if r["call"] == k],
                    **evidence(rd, frames),
                }
            )
        insist(
            a.get("interrupted", False) is (not checks)
            and (bool(checks) or kind == "save"),
            "unexplained missing check",
        )
        clocks = {}
        for name, start in (("sent", sent), ("issue", issue)):
            clocks[name + "_to_publication"] = (
                checks[0]["publication"] - start if checks else None
            )
            clocks[name + "_to_read"] = (
                reads[checks[0]["call"]]["end"] - start if checks else None
            )
            clocks[name + "_to_verdict"] = last - start if checks else None
        yield {
            **base,
            "action": index,
            "before": first,
            "checks": checks,
            "times": clocks,
        }
    equal(len(by_action), pos, "all check reads")


def eligibility(raw, q, actions, indices, took, reason):
    """Recover attempts by the query interval, independently of attempt order joins."""
    journal = [
        (i, a)
        for i, a in enumerate(raw["attempts"])
        if a["kind"] == "navigate" and ns(q["start"]) <= ns(a["at"]) <= ns(q["end"])
    ]
    took.extend(i for i, _ in journal)
    stop = None
    records = {r["seq"]: r for r in raw["reads"]}
    initial = raw["commands"][q["first_command"]]
    final = raw["commands"][q["command"]]
    latest = raw["requests"][q["version"] - 1]
    ready = []
    for _, a in journal:
        insist(
            all(
                type(a[k]) is int
                for k in (
                    "seq",
                    "generation",
                    "observation_generation",
                    "owner",
                    "current",
                )
            )
            and a["seq"] in records,
            "bad eligibility record",
        )
        at = ns(a["at"])
        rd = records[a["seq"]]
        equal(rd["generation"], a["observation_generation"], "observed generation")
        equal(q["version"], a["current"], "observed request version")
        insist(ns(latest["registered_at"]) <= at < ns(latest["end"]), "expired attempt")
        if a["reason"] == "ready":
            equal(q["version"], a["owner"], "current attempt owner")
            equal(rd["generation"], a["generation"], "stale attempt")
            insist(len(ready) < len(indices), "extra ready attempt")
            act = actions[indices[len(ready)]]
            equal(act["before"], a["seq"], "attempt and dispatch")
            if ready:
                prior = actions[indices[len(ready) - 1]]["checks"][-1]["at"]
                insist(prior <= at <= act["issue"], "post-action eligibility")
            else:
                insist(
                    max(ns(final["end"]), ns(rd["end"])) <= at <= ns(q["ready"]),
                    "initial eligibility",
                )
            ready.append(at)
        else:
            insist(
                not ready and stop is None and reason != "none", "extra blocked attempt"
            )
            equal(initial["seq"], a["seq"], "rejected input")
            equal(initial["version"], a["owner"], "rejected owner")
            new = records[actions[indices[0]]["before"]]
            insist(
                ns(initial["end"]) <= at <= ns(new["after"])
                and new["generation"] >= a["generation"],
                "stale replacement",
            )
            if reason == "revision":
                equal("obsolete", a["reason"])
            else:
                equal("changed_view", a["reason"])
                insist(rd["generation"] < a["generation"], "unchanged view")
            stop = at
    equal(reason == "none", stop is None, "missing block")
    equal(len(indices), len(ready), "ready count")
    return stop, ready


def navigation(raw, old, actions, reads):
    route, taken = [], []
    for j, (q, saved) in enumerate(zip(raw["queries"], old["queries"], strict=True)):
        insist(
            all(
                type(q[k]) is int
                for k in (
                    "version",
                    "proposal",
                    "first_command",
                    "command",
                    "initial_seq",
                    "first_action",
                    "action_end",
                )
            )
            and type(saved["entry_index"]) is int
            and type(q["displaced"]) is bool
            and 0 <= q["first_action"] < q["action_end"] <= len(actions)
            and 0 <= q["first_command"] <= q["command"] < len(raw["commands"])
            and q["command"] - q["first_command"] in (0, 1),
            "invalid navigation references",
        )
        seq = q["initial_seq"]
        i = next(k for k, r in enumerate(reads) if r["source"] == seq)
        selection = list(range(q["first_action"], q["action_end"]))
        route.extend(selection)
        origin = ns(q["start"])
        insist(selection, "missing navigation")
        first = actions[selection[0]]["issue"]
        opener = selection[-1]
        final = raw["actions"][selection[-1]]
        accept = ns(final["checks"][-1]["at"])
        cmd = raw["commands"][q["first_command"]]
        last_cmd = raw["commands"][q["command"]]
        insist(
            all(
                type(c["seq"]) is type(c["version"]) is int
                and 1 <= c["version"] <= len(raw["requests"])
                for c in (cmd, last_cmd)
            )
            and 0 <= q["proposal"] < 12,
            "bad original command",
        )
        request = raw["requests"][cmd["version"] - 1]
        live = raw["requests"][last_cmd["version"] - 1]
        submitted = ns(request["submitted_at"])
        proposal, ready = ns(cmd["end"]), ns(q["ready"])
        active = [
            r for r in raw["requests"] if ns(r["submitted_at"]) <= first < ns(r["end"])
        ]
        equal([live], active, "no unique active request")
        equal(request["version"], cmd["version"], "first version")
        equal(live["version"], last_cmd["version"], "command version")
        equal(live["version"], q["version"], "navigation version")
        equal(last_cmd["proposal"], q["proposal"], "final proposal")
        insist(
            submitted <= ns(request["registered_at"]) <= origin == reads[i]["after"]
            and reads[i]["end"] <= ns(cmd["start"]) <= proposal <= ready <= first
            and ns(last_cmd["end"]) <= ready
            and accept <= ns(q["end"]) <= ns(live["end"]),
            "wrong navigation chronology",
        )
        follow = [
            (k, r)
            for k, r in enumerate(reads)
            if reads[i]["end"] <= r["start"] and k > i and r["end"] <= ready
        ]
        equal(
            int(q["displaced"] or q["command"] != q["first_command"]),
            len(follow),
            "reread count",
        )
        revised = at = again = link = None
        reason = "none"
        if follow:
            link, rd = follow[0]
            again, at = rd["source"], rd["end"]
            reason = old["sites"][str(again)]
            insist(
                link == i + 1 and proposal <= rd["after"] and rd["source"] > seq,
                "nonadjacent or premature reread",
            )
        if live is not request:
            revised = ns(live["submitted_at"])
            equal("revision", reason)
            equal(cmd["version"] + 1, q["version"])
            equal(revised, ns(request["invalidated_at"]), "old owner invalidated")
            equal(revised, ns(request["end"]), "old owner expiry")
            equal(again, last_cmd["seq"])
            insist(
                proposal <= revised <= ns(live["registered_at"]) <= reads[link]["after"]
                and at <= ns(last_cmd["start"]) <= ns(last_cmd["end"]),
                "replacement order",
            )
        else:
            equal(q["command"], q["first_command"])
            equal("displacement" if q["displaced"] else "none", reason)
        equal(reason, saved["reread"])
        equal(again, saved["reread_seq"])
        captured = raw["captures"][seq - 1]
        predictions = [o for o in raw["readings"] if o["seq"] == seq]
        equal(1, len(predictions), "query prediction")
        forecast = predictions[0]
        pos = sum(o["seq"] < seq and o["source"] == o["seq"] for o in raw["readings"])
        span = raw["timings"]["cpu_reader"][pos]
        insist(
            origin <= ns(captured["start"]) and forecast["source"] == seq,
            "invalid query image",
        )
        stopped, eligible = eligibility(raw, q, actions, selection, taken, reason)
        page = raw["outcomes"][j // 2]["queries"][j % 2]
        target = chr(65 + q["proposal"])
        equal(
            [j, q["action_end"], target, target, [target]],
            [
                page["index"],
                page["action_end"],
                saved["target"],
                page["window"],
                page["opens"],
            ],
            "recorded page response",
        )
        equal(
            [">"] * (len(selection) - 1) + [target],
            [e["event"] for e in page["events"]],
            "event order",
        )
        insist(
            all(e["outcome"] == "applied" for e in page["events"])
            and ns(q["end"]) <= ns(page["settled"]),
            "unsettled navigation",
        )
        prior = seq if again is None else again
        for k in selection:
            act = raw["actions"][k]
            equal("open" if k == opener else "page", act["kind"])
            equal(target, act["goal"], "navigation goal")
            equal("accept", act["checks"][-1]["verdict"], "navigation failed")
            equal(prior, actions[k]["before"], "enacted frame")
            equal(live["version"], raw["actions"][k]["version"], "enacted version")
            insist(actions[k]["issue"] < ns(live["end"]), "action after expiry")
            prior = actions[k]["checks"][-1]["source"]
        insist(
            saved["correct"] is True
            and saved["timely"] is (first - origin < 30_000_000)
            and saved["source"] == saved["delivered"] == cmd["seq"] == seq
            and saved["entry_index"] == i
            and (saved["job"], saved["position"]) == divmod(j, 2)
            and saved["route"] == [actions[k]["kind"] for k in selection]
            and final["kind"] == "open"
            and final["checks"][-1]["verdict"] == "accept",
            "changed query records",
        )
        for name, t in {
            "submitted": submitted,
            "query": origin,
            "entry": reads[i]["start"],
            "capture_start": ns(captured["start"]),
            "capture_end": ns(captured["end"]),
            "reader_start": ns(span["start"]),
            "reader_end": ns(span["end"]),
            "prediction": ns(forecast["end"]),
            "publication": ns(forecast["published_at"]),
            "read": reads[i]["end"],
            "proposal": proposal,
            "revision": revised,
            "reread": at,
            "ready": ready,
            "first_issue": first,
            "open_issue": actions[opener]["issue"],
            "open_return": actions[opener]["sent"],
            "accept": accept,
            "end": ns(q["end"]),
        }.items():
            equal(t, saved["clock_ns"][name], "query." + name)
        yield {
            "source": seq,
            "start": origin,
            "call": i,
            "initial_version": request["version"],
            "version": live["version"],
            "submitted": submitted,
            "first_proposal": proposal,
            "revision": revised,
            "reread": reason,
            "reread_call": link,
            "reread_source": again,
            "blocked_at": stopped,
            "ready_checks": eligible,
            "ready": ready,
            "first_issue": first - origin,
            "to_open_issue": actions[opener]["issue"] - origin,
            "to_open_return": actions[opener]["sent"] - origin,
            "accept": accept - origin,
            "end": ns(q["end"]),
            "actions": selection,
        }
    equal([i for i, a in enumerate(actions) if a["kind"] != "save"], route, "coverage")
    equal(
        [i for i, a in enumerate(raw["attempts"]) if a["kind"] == "navigate"],
        taken,
        "eligible attempts",
    )


def reconstruct(identity, raw, old):
    tags = lookup(raw)
    calls, labels, refused = consumers(raw, old)
    frames = frame_rows(raw, old, tags, calls, labels, refused)
    attempts = list(rejection_rows(frames, calls, refused))
    actions = list(action_rows(raw, old, frames, calls, attempts))
    stop = ns(raw["producer_end"]["closing_at"])
    equal(stop, old["closing"], "close")
    return {
        **identity,
        "closing": stop,
        "frames": frames,
        "calls": calls,
        "rejects": attempts,
        "actions": actions,
        "queries": list(navigation(raw, old, actions, calls)),
    }
