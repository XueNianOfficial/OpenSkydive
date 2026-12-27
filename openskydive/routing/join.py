"""Attach outcomes only after all T and E marks for this session are fixed."""

from bisect import bisect_left, bisect_right

from ..demand.timeline import ns
from .inputs import label, shared
from .marker import CONDITIONS, require


def frames(row, other, marks, flags, rejections):
    entries = {o["entry_seq"]: o["seq"] for o in row["readings"]}
    inverse = {j: i for i, j in entries.items()}
    rejected = {i: k for _, k, i in rejections}
    sources = {rd["source"]: k for k, rd in enumerate(other["calls"])}
    require(
        len(entries) == len(inverse) == len(row["readings"])
        and entries.keys() == marks["E"].keys()
        and flags.keys() == marks["T"].keys()
        and len(rejected) == len(rejections)
        and len(sources) == len(other["calls"]),
        "ambiguous frame use",
    )
    result = []
    for f in other["frames"]:
        seq = f["seq"]
        use = sources.get(seq)
        origin = inverse.get(seq)
        entry = marks["E"].get(seq)
        observation = f["observation"]
        item = {
            "seq": seq,
            "start": f["start"],
            "T": marks["T"][seq].record(),
            "E": entry.record() if entry else None,
            "encoded": entries.get(seq),
            "entry": origin,
            "observation": observation,
            "source_call": use,
            "site": other["sites"][str(seq)] if use is not None else None,
            "rejected_by": rejected.get(seq),
            "flags": f["flags"],
        }
        require(
            (origin is None) == flags[seq]["no_observation"]
            and (origin is None) == (observation is None)
            and f["end"] == item["T"]["at"]
            and (use is not None) == flags[seq]["source"]
            and (seq in rejected) == flags[seq]["rejected"],
            "wrong disposition",
        )
        if use is not None:
            call = other["calls"][use]
            require(
                flags[seq]["forward"]
                and flags[seq]["live"]
                and call["end"] >= observation["published_at"]
                and all(
                    m.call is None or use >= m.call
                    for m in (marks["T"][seq], marks["E"][origin])
                ),
                "source used by earlier read or without live evidence",
            )
        result.append(item)
    return result


def outcome(mark, subset, call):
    if mark is None:
        return "no_entry"
    if mark.selected(subset):
        return "hit" if mark.call == call else "different_call"
    return mark.category


def rejected(row, other, marks, attempts):
    """Keep every rejection, including several attempts from the same outer get."""
    for r, (at, k, seq) in zip(row["rejects"], attempts, strict=True):
        rd = other["calls"][k]
        src = r["source"]
        now = other["frames"][seq - 1]
        earlier = other["frames"][src - 1]
        obs = now["observation"]
        next_f = other["frames"][seq] if seq < len(other["frames"]) else None
        require(
            k >= 0
            and at == ns(r["end"])
            and seq == r["seq"]
            and 0 < src < seq
            and (rd["start"], rd["after"], rd["min_seq"])
            == (ns(r["start"]), ns(r["after"]), r["min_seq"])
            and rd["start"] <= at < rd["end"]
            and src <= rd["min_seq"] < seq < rd["source"]
            and obs["source"] == src
            and "cache" in now["flags"]
            and "live" in now["flags"]
            and "forward" in earlier["flags"]
            and "live" in earlier["flags"]
            and rd["after"] <= earlier["start"]
            and earlier["observation"]["published_at"] <= obs["published_at"] <= at,
            "unbound cache rejection",
        )
        outcomes, times = {}, {}
        for condition in CONDITIONS:
            stage, subset = condition.split("/")
            mark = marks[stage].get(seq)
            status = outcome(mark, subset, k)
            outcomes[condition] = status
            times[condition] = at - mark.at if status == "hit" else None
            require(status != "hit" or times[condition] >= 0, "mark after rejection")
            require(
                mark is None or mark.call is None or mark.call <= k,
                "rejection predates marker owner",
            )
        yield {
            "call": k,
            "at": at,
            "seq": seq,
            "cached_source": src,
            "prior_publication": earlier["observation"]["published_at"],
            "published": obs["published_at"],
            "outcome": outcomes,
            "mark_to_rejection": times,
            "next_start": next_f["start"] if next_f else None,
            "next_end": next_f["end"] if next_f else None,
            "read_source": rd["source"],
            "to_read": rd["end"] - at,
        }


def first(call, frames, starts, ends):
    """The raw eligible suffix, first later return and first live real publication."""
    index = max(call["min_seq"], bisect_left(starts, call["after"]))
    entry = call["start"]
    later = max(index, bisect_right(ends, entry))
    stop = bisect_right(ends, call["end"])
    source = call["source"]
    require(index < source <= stop, "read lacks an eligible capture")
    published = next(
        (
            f
            for f in frames[index:stop]
            if {"forward", "live"} <= set(f["flags"])
            and f["observation"]["source"] == f["seq"]
            and f["observation"]["published_at"] <= call["end"]
        ),
        None,
    )
    require(published is not None and published["seq"] <= source, "no live source")
    return {
        "first": index + 1,
        "available_before": max(0, bisect_left(ends, entry) - index),
        "at_entry": max(0, later - max(index, bisect_left(ends, entry))),
        "first_later": later + 1 if later < len(ends) else None,
        "later_during_call": later < stop,
        "eligible_returns": stop - index,
        "skipped": source - 1 - index,
        "first_live": published["seq"],
        "publication": published["observation"]["published_at"],
    }


def waiting(marks, calls):
    """Preserve candidate IDs at the probe, including unread and replaced images."""
    result = [{name: [] for name in CONDITIONS} for _ in calls]
    for name in CONDITIONS:
        stage, subset = name.split("/")
        for seq, mark in marks[stage].items():
            if not mark.selected(subset):
                continue
            require(
                type(mark.call) is int and 0 <= mark.call < len(calls),
                "missing candidate owner",
            )
            call = calls[mark.call]
            require(
                call["start"] < mark.at < call["end"] and seq > call["min_seq"] > 0,
                "candidate is not owned by a pending check",
            )
            result[mark.call][name].append(seq)
    return result


def actions(row, other, refused, candidates):
    calls = other["calls"]
    reads = {rd["seq"]: k for k, rd in enumerate(calls)}
    expected = [k for seq, k in reads.items() if other["sites"][str(seq)] == "check"]
    captures = other["frames"]
    starts = [f["start"] for f in captures]
    ends = [f["end"] for f in captures]
    previous, actual = 0, []
    for index, (a, brief) in enumerate(
        zip(row["actions"], other["actions"], strict=True)
    ):
        kind, issue, sent = (brief[k] for k in ("kind", "issue", "sent"))
        initial = a["draft_seq"] if kind == "save" else a["seq"]
        require(
            kind in ("page", "open", "save")
            and previous <= issue <= sent
            and (
                (a["checks"] and a.get("interrupted", False) is False)
                or (not a["checks"] and kind == "save" and a.get("interrupted") is True)
            ),
            "invalid action interval or unexplained missing checks",
        )
        previous, minimum, checks = sent, initial, []
        for j, c in enumerate(a["checks"]):
            k = reads[c["seq"]]
            rd, at = calls[k], ns(c["at"])
            require(
                rd["after"] == sent
                and rd["min_seq"] == minimum
                and previous <= rd["start"] <= rd["end"] <= at
                and c["verdict"] in ("wait", "accept", "retry")
                and (c["verdict"] == "wait") == (j + 1 < len(a["checks"])),
                "wrong action, sequence, time or WAIT chain",
            )
            actual.append(k)
            checks.append(
                {
                    "call": k,
                    "at": at,
                    "source": rd["source"],
                    "marked": candidates[k],
                    "rejections": [i for i, r in enumerate(refused) if r["call"] == k],
                    "entry_to_read": rd["end"] - rd["start"],
                    **first(rd, captures, starts, ends),
                }
            )
            previous, minimum = at, c["seq"]
        response = {
            "publication": checks[0]["publication"] if checks else None,
            "read": calls[checks[0]["call"]]["end"] if checks else None,
            "verdict": checks[-1]["at"] if checks else None,
        }
        yield {
            **brief,
            "action": index,
            "before": initial,
            "checks": checks,
            "times": {
                f"{origin}_to_{key}": None if t is None else t - brief[origin]
                for origin in ("issue", "sent")
                for key, t in response.items()
            },
        }
    require(
        actual == expected and all(r["call"] in actual for r in refused),
        "orphan check or rejection",
    )


def attempt(attempts, read, *, owner, current, reason, earliest, latest):
    """Check a recorded Actor.eligible decision against its actual observation."""
    item = next(attempts, None)
    require(item is not None, "missing navigation eligibility check")
    at = ns(item["at"])
    require(
        all(
            type(item[k]) is int
            for k in ("owner", "current", "generation", "observation_generation", "seq")
        )
        and item["seq"] == read["seq"]
        and item["observation_generation"] == read["generation"]
        and item["current"] == current
        and item["owner"] == owner
        and item["reason"] == reason
        and earliest <= at <= latest,
        "navigation eligibility mismatch",
    )
    if reason == "ready":
        require(item["generation"] == read["generation"], "obsolete ready image")
    elif reason == "changed_view":
        require(item["generation"] > read["generation"], "unchanged displacement")
    return at, item["generation"]


def decision(row, other, q, saved, chain, attempts):
    """Bind the dispatched frame separately from the first proposal's input.

    A displacement gets a new image but keeps the same command. A revision
    replaces both. These post-mark joins never enter the scanner.
    """
    i, first, last = saved["entry_index"], q["first_command"], q["command"]
    require(
        type(i) is type(first) is type(last) is int
        and 0 <= i < len(other["calls"])
        and 0 <= first <= last < len(row["commands"])
        and last - first <= 1
        and type(q["displaced"]) is bool
        and not (last != first and q["displaced"]),
        "ambiguous command path",
    )
    initial = other["calls"][i]
    a, b = row["commands"][first], row["commands"][last]
    original, final = a["version"], q["version"]
    changed = first != last
    reason = "revision" if changed else "displacement" if q["displaced"] else "none"
    require(
        type(original) is type(final) is type(b["version"]) is int
        and type(q["proposal"]) is type(b["proposal"]) is int
        and type(a["seq"]) is type(b["seq"]) is int
        and 0 <= q["proposal"] < 12
        and 1 <= original <= final <= len(row["requests"])
        and original + int(changed) == final == b["version"]
        and saved["reread"] == reason
        and initial["seq"] == a["seq"]
        and initial["end"] <= ns(a["start"]) <= ns(a["end"]),
        "wrong initial source or owner",
    )
    request, current = (row["requests"][k - 1] for k in (original, final))
    submitted = ns(request["submitted_at"])
    revision = ns(current["submitted_at"]) if changed else None
    ready, proposed = ns(q["ready"]), ns(a["end"])
    require(
        type(request["version"]) is type(current["version"]) is int
        and request["version"] == original
        and current["version"] == final
        and submitted <= ns(request["registered_at"]) <= ns(q["start"])
        and proposed <= ns(b["end"]) <= ready
        and b["proposal"] == q["proposal"]
        and ns(q["end"]) <= ns(current["end"])
        and (
            not changed
            or ns(request["invalidated_at"]) == revision == ns(request["end"])
        ),
        "wrong command version, proposal or submission",
    )
    again, link, read_at, blocked = None, None, None, None
    if reason != "none":
        link = i + 1
        require(link < len(other["calls"]), "missing reread")
        rd = other["calls"][link]
        again, read_at = rd["source"], rd["end"]
        require(
            other["sites"][str(again)] == reason
            and initial["source"] < again
            and proposed <= rd["after"] <= rd["start"] <= read_at <= ready,
            "wrong reread clock or attribution",
        )
        blocked, generation = attempt(
            attempts,
            row["reads"][i],
            owner=original,
            current=final,
            reason="obsolete" if changed else "changed_view",
            earliest=max(proposed, ns(current["registered_at"])),
            latest=rd["after"],
        )
        require(row["reads"][link]["generation"] >= generation, "stale reread")
        if changed:
            require(
                proposed <= revision <= ns(current["registered_at"]) <= rd["after"]
                and again == b["seq"]
                and read_at <= ns(b["start"]) <= ns(b["end"]),
                "replacement command used the wrong read",
            )
    clk = saved["clock_ns"]
    require(
        saved["reread_seq"] == again
        and clk["proposal"] == proposed
        and clk["reread"] == read_at
        and clk["ready"] == ready,
        "different recorded decision",
    )
    before, prior = again or initial["source"], ready
    reads = {rd["seq"]: rd for rd in row["reads"]}
    ready_checks = []
    for index, act in enumerate(chain):
        require(
            type(act["seq"]) is type(act["version"]) is int
            and act["seq"] == before
            and act["version"] == final
            and prior <= ns(act["issue"]) < ns(current["end"])
            and act["checks"],
            "dispatch not bound to the current decision",
        )
        eligible, _ = attempt(
            attempts,
            reads[before],
            owner=final,
            current=final,
            reason="ready",
            earliest=prior if index else max(ns(b["end"]), ns(reads[before]["end"])),
            latest=ns(act["issue"]) if index else ready,
        )
        ready_checks.append(eligible)
        before, prior = act["checks"][-1]["seq"], ns(act["checks"][-1]["at"])
    require(prior <= ns(q["end"]), "navigation ended early")
    return {
        "initial_version": original,
        "version": final,
        "submitted": submitted,
        "first_proposal": proposed,
        "revision": revision,
        "reread": reason,
        "reread_call": link,
        "reread_source": again,
        "blocked_at": blocked,
        "ready_checks": ready_checks,
        "ready": ready,
    }


def queries(row, other):
    attempts = (a for a in row["attempts"] if a["kind"] == "navigate")
    for j, (q, saved) in enumerate(zip(row["queries"], other["queries"], strict=True)):
        require(
            type(q["first_action"])
            is type(q["action_end"])
            is type(q["initial_seq"])
            is int
            and 0 <= q["first_action"] < q["action_end"] <= len(row["actions"]),
            "invalid navigation interval",
        )
        chain = row["actions"][q["first_action"] : q["action_end"]]
        start, clk = ns(q["start"]), saved["clock_ns"]
        path = decision(row, other, q, saved, chain, attempts)
        initial = other["calls"][saved["entry_index"]]
        frame = other["frames"][initial["source"] - 1]
        obs = frame["observation"]
        require(
            start <= frame["start"] <= frame["end"] <= obs["reader"][0]
            and clk["capture_start"] == frame["start"]
            and clk["capture_end"] == frame["end"]
            and [clk["reader_start"], clk["reader_end"]] == obs["reader"]
            and clk["prediction"] == obs["end"]
            and clk["publication"] == obs["published_at"],
            "different initial observation clock",
        )
        issue = ns(chain[0]["issue"])
        result = row["outcomes"][j // 2]["queries"][j % 2]
        goal = "ABCDEFGHIJKL"[q["proposal"]]
        require(
            result["index"] == j
            and result["action_end"] == q["action_end"]
            and result["opens"] == [goal]
            and result["window"] == saved["target"] == goal
            and ns(q["end"]) <= ns(result["settled"])
            and chain[-1]["kind"] == "open"
            and len(chain) == len(result["events"])
            and all(
                a["kind"] in ("page", "open")
                and a["goal"] == goal
                and a["checks"][-1]["verdict"] == "accept"
                and event["event"] == (goal if a["kind"] == "open" else ">")
                and event["outcome"] == "applied"
                for a, event in zip(chain, result["events"], strict=True)
            ),
            "different applied navigation",
        )
        opens = [a for a in chain if a["kind"] == "open"]
        require(len(opens) == 1, "unexpected additional open")
        opening = ns(opens[0]["issue"])
        returned = ns(opens[0]["sent"])
        accept = ns(opens[0]["checks"][-1]["at"])
        require(
            divmod(j, 2) == (saved["job"], saved["position"])
            and saved["delivered"]
            == saved["source"]
            == initial["seq"]
            == q["initial_seq"]
            and other["sites"][str(initial["seq"])] == "query"
            and clk["submitted"] == path["submitted"]
            and clk["revision"] == path["revision"]
            and clk["query"] == start == initial["after"]
            and clk["entry"] == initial["start"]
            and clk["read"] == initial["end"]
            and clk["first_issue"] == issue
            and clk["open_issue"] == opening
            and clk["open_return"] == returned
            and clk["accept"] == accept
            and clk["end"] == ns(q["end"])
            and saved["route"] == [a["kind"] for a in chain]
            and saved["timely"] is (issue - start < 30_000_000)
            and saved["correct"] is True,
            "different original query",
        )
        yield {
            "source": saved["source"],
            "call": saved["entry_index"],
            "start": start,
            **path,
            "end": ns(q["end"]),
            "actions": list(range(q["first_action"], q["action_end"])),
            "first_issue": issue - start,
            "to_open_issue": opening - start,
            "to_open_return": returned - start,
            "accept": accept - start,
        }
    require(next(attempts, None) is None, "extra navigation attempt")


def session(identity, row, other):
    marks = label(row)
    flags, attempts = shared(row, other)
    attached = frames(row, other, marks, flags, attempts)
    refused = list(rejected(row, other, marks, attempts))
    ordered = list(actions(row, other, refused, waiting(marks, other["calls"])))
    aligned = list(queries(row, other))
    for act in ordered:
        before = attached[act["before"] - 1]
        k = before["source_call"]
        require(k is not None and before["seq"] == act["before"], "unread baseline")
        rd = other["calls"][k]
        if act["kind"] == "save":
            require(
                before["site"] == "draft"
                and act["issue"] <= rd["start"] <= rd["end"] <= act["sent"],
                "wrong draft read",
            )
        else:
            require(rd["end"] <= act["issue"], "late pre-action frame")
    require(
        [a for q in aligned for a in q["actions"]]
        == [a["action"] for a in ordered if a["kind"] != "save"],
        "missing or reused navigation",
    )
    return {
        **identity,
        "closing": other["closing"],
        "frames": attached,
        "calls": other["calls"],
        "rejects": refused,
        "actions": ordered,
        "queries": aligned,
    }
