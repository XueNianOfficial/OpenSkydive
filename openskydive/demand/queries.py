"""Align original reads and navigations after the demand marks have been fixed."""

from bisect import bisect_left

from .evidence import indexed
from .timeline import MS, capture_times, ns, require

NO_REVISION = frozenset(("clean", "refuse", "corrupt", "delay"))
REVISED = frozenset(
    (
        "before_issue",
        "before_enter",
        "before_wait",
        "after_wait",
        "at_receipt",
        "candidate",
        "in_comparison",
    )
)
LIMIT = 30 * MS


def targets(row):
    """Recover the two original bookmarks from actual intact, still-owned writes."""
    schedule = row["schedule"]
    work, backup = schedule["work"], schedule["backup"]
    require(
        len(schedule["jobs"]) == len(NO_REVISION | REVISED)
        and {job["condition"] for job in schedule["jobs"]} == NO_REVISION | REVISED,
        "missing or duplicate condition",
    )
    jobs = zip(schedule["jobs"], row["transactions"], row["outcomes"], strict=True)
    for j, (job, tx, result) in enumerate(jobs):
        kind = job["condition"]
        app = job["foreground"]
        require(
            tx["condition"] == kind
            and type(job["role"]) is int
            and tx["role"] == job["role"] in (0, 1)
            and j == result["index"],
            "different job or condition",
        )
        current = kind in NO_REVISION
        valid = current and result["saves"] == [[app, f"项目进度{j:02d}完成"]]
        require(
            valid == ((tx["delivery"] or {}).get("result") == "committed"),
            "inconsistent original write authority",
        )
        if valid:
            work = app
        role = job["role"] ^ int(not current) ^ int(kind == "after_wait")
        yield (work, backup)[role]
        yield (backup, work)[role]


def predecessor(row, j):
    """The final read of the preceding query, or of this job's save attempt."""
    if j % 2:
        query = row["queries"][j - 1]
        if query["first_action"] < query["action_end"]:
            return row["actions"][query["action_end"] - 1]["checks"][-1]["seq"]
        candidates = [
            a["seq"]
            for a in row["attempts"]
            if a["kind"] == "navigate"
            and a["reason"] == "ready"
            and a["owner"] == query["version"]
            and ns(query["start"]) <= ns(a["at"]) <= ns(query["ready"])
        ]
        require(len(candidates) == 1, "ambiguous unissued query")
        return candidates[0]
    tx = row["transactions"][j // 2]
    if tx["ordinal"] is None:
        return tx["seq"]
    save = row["actions"][tx["ordinal"]]
    require(save["kind"] == "save" and save["seq"] == tx["seq"], "wrong predecessor")
    return save["checks"][-1]["seq"] if save["checks"] else save["draft_seq"]


def navigation(row, j, target):
    """Match the historical job_result navigation requirements. Keep absent events null."""
    q = row["queries"][j]
    require(
        0 <= q["first_action"] <= q["action_end"] <= len(row["actions"]),
        "invalid action slice",
    )
    actions = row["actions"][q["first_action"] : q["action_end"]]
    actual = row["outcomes"][j // 2]["queries"][j % 2]
    require(
        actual["index"] == j
        and actual["action_end"] == q["action_end"]
        and all(
            a["kind"] in ("page", "open") and a["version"] == q["version"]
            for a in actions
        ),
        "wrong navigation outcome",
    )
    correct = bool(
        actions
        and actual["opens"] == [target]
        and actual["window"] == target
        and actions[-1]["kind"] == "open"
        and all(e["outcome"] == "applied" for e in actual["events"])
        and all(a["checks"] and a["checks"][-1]["verdict"] == "accept" for a in actions)
    )
    opens = [a for a in actions if a["kind"] == "open"]
    first = ns(actions[0]["issue"]) if actions else None
    at = next(
        (ns(c["at"]) for a in opens for c in a["checks"] if c["verdict"] == "accept"),
        None,
    )
    return correct, {
        "first_issue": first,
        "open_issue": ns(opens[0]["issue"]) if opens else None,
        "open_return": ns(opens[0]["sent"]) if opens else None,
        "accept": at,
        "end": ns(q["end"]),
    }


def intersection(window, anchor, entry, cross):
    """The triggering get must be unique, not even tied with expiry."""
    mark = window["marks"].get(anchor)
    covers = window["covered_by"].get(cross, [])
    unique = bool(mark and mark["causes"] == [("get", entry)])
    covered = anchor in covers
    adjacent = cross == anchor + 1
    return {
        "marked": mark is not None,
        "initial_only": unique,
        "near_covered": bool(mark and anchor + 1 in mark["covered"]),
        "anchor_covers_cross": covered,
        "any_covers_cross": bool(covers),
        "other_covers_cross": any(k != anchor for k in covers),
        "match": unique and adjacent and covered,
    }


def elapsed(a, b):
    if a is None or b is None:
        return None
    require(b >= a, "reversed interval")
    return b - a


def timely(duration):
    return duration is not None and duration < LIMIT


def decision(row, q, read, replacement, changed):
    """Reconstruct the final decision with the actual reread and authority checks."""
    initial = row["commands"][q["first_command"]]
    final = row["commands"][q["command"]]
    active_seq = read["seq"]
    revision = None
    if changed or q["displaced"]:
        require(
            replacement is not None
            and ns(initial["end"]) <= ns(replacement["after"])
            and ns(replacement["end"]) <= ns(q["ready"]),
            "missing original replacement",
        )
        active_seq = replacement["seq"]
        if changed:
            update = row["requests"][q["version"] - 1]
            revision = ns(update["submitted_at"])
            require(
                ns(initial["end"]) <= revision <= ns(replacement["after"])
                and final["purpose"] == update["purpose"] == "change_before_click"
                and final["seq"] == active_seq
                and ns(replacement["end"]) <= ns(final["start"]) <= ns(final["end"]),
                "different replacement command",
            )
    require(
        final["version"] == q["version"]
        and ns(final["end"]) <= ns(q["ready"])
        and q["proposal"] == final["proposal"],
        "invalid final proposal",
    )
    previous = ns(q["ready"])
    for action in row["actions"][q["first_action"] : q["action_end"]]:
        require(
            action["seq"] == active_seq
            and previous <= ns(action["issue"]) <= ns(action["sent"]),
            "action not bound to its original read",
        )
        previous = ns(action["sent"])
        for c in action["checks"]:
            active_seq = c["seq"]
            require(previous <= ns(c["at"]), "reordered navigation checks")
            previous = ns(c["at"])
    require(previous <= ns(q["end"]), "query ended early")
    return revision


def measure(clock):
    start = clock["query"]
    out = {
        "previous_return_to_query": start - clock["previous_return"],
        "previous_read_to_query": start - clock["previous_end"],
        "submit_to_query": start - clock["submitted"],
        "query_to_get": clock["entry"] - start,
        "cross_age": elapsed(clock["cross_start"], start),
        "cross_remaining": elapsed(start, clock["cross_end"]),
        "wait": clock["capture_start"] - start,
        "capture": clock["capture_end"] - clock["capture_start"],
        "reader": clock["reader_end"] - clock["reader_start"],
        "capture_to_reader": clock["reader_start"] - clock["capture_end"],
        "post_reader": clock["prediction"] - clock["reader_end"],
        "publication_delay": clock["publication"] - clock["prediction"],
        "publication_to_read": clock["read"] - clock["publication"],
        "return_to_read": clock["read"] - clock["capture_end"],
        "read_to_first_issue": elapsed(clock["read"], clock["first_issue"]),
        "revision_to_first_issue": elapsed(clock["revision"], clock["first_issue"]),
        "revision_to_accept": elapsed(clock["revision"], clock["accept"]),
        **{
            "query_to_" + k: elapsed(start, clock[k])
            for k in (
                "capture_end",
                "prediction",
                "publication",
                "read",
                "proposal",
                "ready",
                "first_issue",
                "open_issue",
                "open_return",
                "accept",
                "end",
            )
        },
    }
    require(
        all(x is None or x >= 0 for x in out.values())
        and (out["cross_remaining"] or 0) <= out["wait"]
        and sum(
            out[k]
            for k in (
                "capture_to_reader",
                "reader",
                "post_reader",
                "publication_delay",
                "publication_to_read",
            )
        )
        == out["return_to_read"]
        and out["wait"] + out["capture"] + out["return_to_read"] == out["query_to_read"]
        and (
            out["query_to_first_issue"] is None
            or out["query_to_first_issue"]
            == out["query_to_read"] + out["read_to_first_issue"]
        ),
        "incomplete first-read timing",
    )
    return out


def align(row, windows, observations, spans):
    starts, ends = capture_times(row["captures"])
    reads = indexed(row["reads"])
    order = list(reads)
    for j, (q, goal) in enumerate(zip(row["queries"], targets(row), strict=True)):
        initial = reads[q["initial_seq"]]
        entry = order.index(q["initial_seq"])
        prev = predecessor(row, j)
        require(entry > 0 and order[entry - 1] == prev, "missing preceding read")
        prior = reads[prev]
        i, src = prior["source"], initial["source"]
        t = ends[i - 1]
        q0 = ns(q["start"])
        k = bisect_left(starts, q0)
        # k is both the number of starts before q0 and the 1-based final such frame.
        require(
            t <= ns(prior["end"]) <= q0 == ns(initial["after"]) <= ns(initial["start"])
            and i <= k < src
            and starts[k] >= q0
            and starts[k - 1] < q0,
            "query, call and capture origins do not agree",
        )
        cross = k if ends[k - 1] > q0 else None
        cmd = row["commands"][q["first_command"]]
        submission = row["requests"][cmd["version"] - 1]
        condition = row["transactions"][j // 2]["condition"]
        revision = q["command"] != q["first_command"]
        displaced = q["displaced"]
        require(
            cmd["seq"] == initial["seq"]
            and submission["purpose"]
            == cmd["purpose"]
            == ("resume" if j % 2 == 0 else "other_role")
            and submission["version"] == cmd["version"]
            and ns(submission["submitted_at"]) <= ns(submission["registered_at"]) <= q0
            and ns(initial["end"]) <= ns(cmd["start"]) <= ns(cmd["end"])
            and revision == (j % 2 == 0 and condition == "after_wait")
            and displaced is (j % 2 == 0 and condition == "at_receipt"),
            "wrong initial proposal or reread",
        )
        correct, nav = navigation(row, j, goal)
        replacement = (
            reads[order[entry + 1]]
            if (revision or displaced) and entry + 1 < len(order)
            else None
        )
        change = decision(row, q, initial, replacement, revision)
        clock = {
            "previous_return": t,
            "previous_end": ns(prior["end"]),
            "submitted": ns(submission["submitted_at"]),
            "query": q0,
            "entry": ns(initial["start"]),
            "cross_start": starts[k - 1] if cross else None,
            "cross_end": ends[k - 1] if cross else None,
            "capture_start": starts[src - 1],
            "capture_end": ends[src - 1],
            "reader_start": ns(spans[src]["start"]),
            "reader_end": ns(spans[src]["end"]),
            "prediction": ns(observations[src]["end"]),
            "publication": ns(observations[src]["published_at"]),
            "read": ns(initial["end"]),
            "proposal": ns(cmd["end"]),
            "revision": change,
            "reread": ns(replacement["end"]) if replacement else None,
            "ready": ns(q["ready"]),
            **nav,
        }
        # The get may have started after acquisition; it must precede read return.
        serial = [
            value
            for key, value in clock.items()
            if value is not None and key not in ("entry", "cross_start")
        ]
        require(
            serial == sorted(serial) and clock["entry"] <= clock["read"],
            "invalid original query clocks",
        )
        times = measure(clock)
        flags = {key: intersection(w, i, entry, cross) for key, w in windows.items()}
        require(
            all(
                not summary["initial_only"]
                or (
                    windows[key]["marks"][i]["u"] == clock["entry"]
                    and clock["entry"] < t + int(key[1:]) * MS
                )
                for key, summary in flags.items()
            ),
            "ambiguous interval end at query get",
        )
        reread = "revision" if revision else "displacement" if displaced else "none"
        yield {
            "job": j // 2,
            "position": j % 2,
            "condition": condition,
            "reread": reread,
            "reread_seq": replacement["seq"] if replacement else None,
            "target": goal,
            "route": [
                a["kind"] for a in row["actions"][q["first_action"] : q["action_end"]]
            ],
            "correct": correct,
            "timely": timely(times["query_to_first_issue"]),
            "previous_seq": prev,
            "anchor": i,
            "entry_index": entry,
            "delivered": initial["seq"],
            "source": src,
            "cross": cross,
            "intervening": k - i,
            "skipped": src - k - 1,
            "clock_ns": clock,
            "times_ns": times,
            "flags": flags,
        }
