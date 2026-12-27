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


def actions(row, other, refused):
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


def queries(row, other):
    for j, (q, saved) in enumerate(zip(row["queries"], other["queries"], strict=True)):
        chain = row["actions"][q["first_action"] : q["action_end"]]
        start, clk = ns(q["start"]), saved["clock_ns"]
        command = row["commands"][q["first_command"]]
        submitted = ns(row["requests"][command["version"] - 1]["submitted_at"])
        initial = other["calls"][saved["entry_index"]]
        revision = (
            ns(row["requests"][q["version"] - 1]["submitted_at"])
            if q["first_command"] != q["command"]
            else None
        )
        issue = ns(chain[0]["issue"]) if chain else None
        accept = next(
            (
                ns(c["at"])
                for a in chain
                if a["kind"] == "open"
                for c in a["checks"]
                if c["verdict"] == "accept"
            ),
            None,
        )
        require(
            0 <= q["first_action"] <= q["action_end"] <= len(row["actions"])
            and divmod(j, 2) == (saved["job"], saved["position"])
            and saved["delivered"]
            == saved["source"]
            == initial["seq"]
            == q["initial_seq"]
            == command["seq"]
            and other["sites"][str(initial["seq"])] == "query"
            and clk["submitted"] == submitted
            and clk["revision"] == revision
            and clk["query"] == start == initial["after"]
            and clk["entry"] == initial["start"]
            and clk["read"] == initial["end"]
            and clk["first_issue"] == issue
            and clk["accept"] == accept
            and clk["end"] == ns(q["end"])
            and saved["route"] == [a["kind"] for a in chain]
            and saved["timely"] is (issue is not None and issue - start < 30_000_000)
            and saved["correct"] is True,
            "different original query",
        )
        yield {
            "source": saved["source"],
            "call": saved["entry_index"],
            "start": start,
            "submitted": submitted,
            "revision": revision,
            "end": ns(q["end"]),
            "actions": list(range(q["first_action"], q["action_end"])),
            "first_issue": issue - start if issue is not None else None,
            "accept": accept - start if accept is not None else None,
        }


def session(identity, row, other):
    marks = label(row)
    flags, attempts = shared(row, other)
    attached = frames(row, other, marks, flags, attempts)
    refused = list(rejected(row, other, marks, attempts))
    ordered = list(actions(row, other, refused))
    aligned = list(queries(row, other))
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
