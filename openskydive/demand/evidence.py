"""Relate each original observation to captures and each outer read to a call site."""

from bisect import bisect_right
from collections import Counter

from .timeline import capture_times, ns, require


def indexed(entries):
    ids = [r["seq"] for r in entries]
    require(
        all(type(k) is int and k > 0 for k in ids) and ids == sorted(set(ids)),
        "ambiguous or unordered sequence",
    )
    return dict(zip(ids, entries, strict=True))


def real_seq(seq):
    require(type(seq) is int and seq > 0, "invalid frame identity")
    return seq


def roles(row):
    """Account for every successful get, including draft reads and WAIT checks."""
    reads = indexed(row["reads"])
    seen = {}

    def assign(seq, label, previous=0, after=None):
        require(real_seq(seq) in reads and seq not in seen, "unbound or reused read")
        rd = reads[seq]
        require(
            rd["min_seq"] == previous
            and (after is None or ns(rd["after"]) == ns(after)),
            "get call site does not match its constraints",
        )
        seen[seq] = label

    for cmd, purpose in zip(
        row["commands"][:3], ("init_work", "init_backup", "init_active"), strict=True
    ):
        require(cmd["purpose"] == purpose, "unknown initial command")
        assign(cmd["seq"], "initialization")
    for tr in row["transactions"]:
        assign(tr["seq"], "foreground")
    for q in row["queries"]:
        assign(q["initial_seq"], "query", after=q["start"])
        changed = q["command"] != q["first_command"]
        require(not (changed and q["displaced"]), "ambiguous re-read reason")
        if changed or q["displaced"]:
            candidates = [
                a["seq"]
                for a in row["attempts"]
                if a["owner"] == q["version"]
                and a["kind"] == "navigate"
                and a["reason"] == "ready"
                and ns(q["start"]) <= ns(a["at"]) <= ns(q["ready"])
            ]
            require(len(candidates) == 1, "could not identify re-read")
            assign(candidates[0], "revision" if changed else "displacement")
    for action in row["actions"]:
        if action["kind"] == "save":
            assign(action["draft_seq"], "draft")
        previous = action.get("draft_seq", action["seq"])
        for check in action["checks"]:
            assign(check["seq"], "check", previous, action["sent"])
            previous = check["seq"]
    require(seen.keys() == reads.keys(), "unclassified get")
    return {k: seen[k] for k in reads}


def observations(row):
    """Recheck real CPU calls, cache provenance, closing and the latest publication."""
    starts, ends = capture_times(row["captures"])
    observations = indexed(row["readings"])
    end = row["producer_end"]
    closing = ns(end["closing_at"])
    drained = ns(end["drained_at"])
    require(
        ns(row["end"]) <= closing <= drained
        and type(end["generation"]) is int
        and end["generation"] >= 0,
        "invalid shutdown",
    )
    discarded = []
    shown, times = [], []
    fresh = [k for k, obs in observations.items() if obs["reason"] != "cache"]
    spans = dict(zip(fresh, row["timings"]["cpu_reader"], strict=True))
    generation = 0
    latest_input = None
    for seq, obs in observations.items():
        src = real_seq(obs["source"])
        a, b = ns(obs["start"]), ns(obs["end"])
        if seq in spans:
            latest_input = seq
        require(
            src == latest_input
            and src in spans
            and src <= seq <= len(starts)
            and (src < seq) == (obs["reason"] == "cache")
            and starts[src - 1] == ns(obs["source_start"])
            and type(obs["generation"]) is int
            and -1 <= obs["generation"] <= end["generation"]
            and obs["generation"] == observations[src]["generation"]
            and (not times or times[-1] <= ns(obs["entry"]))
            and ns(obs["entry"]) <= a
            and ends[seq - 1] <= a <= b,
            "unbound encoding",
        )
        if seq in spans:
            f = spans[seq]
            require(a <= ns(f["start"]) < ns(f["end"]) <= b, "misplaced CPU span")
        if "published_at" not in obs:
            require(
                seq in spans
                and seq == max(observations)
                and a <= closing <= b <= drained
                and not {"signal_closing", "signal_generation"}.intersection(obs),
                "missing publication",
            )
            discarded.append(seq)
            continue
        at = ns(obs["published_at"])
        require(
            b <= at <= closing
            and (not times or at >= times[-1])
            and obs["signal_closing"] is False
            and type(obs["signal_generation"]) is int
            and generation <= obs["signal_generation"] <= end["generation"]
            and obs["generation"] <= obs["signal_generation"],
            "invalid publication clock or generation",
        )
        generation = obs["signal_generation"]
        times.append(at)
        shown.append(seq)
    require(
        discarded == end["unpublished"] and end["latest"] == max(shown, default=0),
        "wrong discard list or final publication",
    )
    for key in ("reads", "rejects"):
        for rd in row[key]:
            stamp = ns(rd["end"])
            i = bisect_right(times, stamp)
            seq, src = real_seq(rd["seq"]), real_seq(rd["source"])
            require(
                i
                and shown[i - 1] == seq
                and stamp <= closing
                and src in spans
                and "published_at" in observations[src]
                and ns(observations[src]["published_at"]) <= times[i - 1]
                and observations[seq]["source"] == src
                and type(rd["generation"]) is int
                and observations[seq]["signal_generation"]
                == observations[seq]["generation"]
                == observations[src]["signal_generation"]
                == rd["generation"]
                and type(rd["min_seq"]) is int
                and 0 <= rd["min_seq"]
                and rd["min_seq"] < seq
                and (src <= rd["min_seq"]) == (key == "rejects")
                and ns(rd["after"]) <= ns(rd["boundary"]) <= starts[src - 1],
                "invalid publication at read or rejection",
            )
    return observations, spans


def flags(row, sites, observed, spans):
    """Use outcome data only after the windows are fixed. Keep flags nonexclusive."""
    delivered = indexed(row["reads"])
    sources = {rd["source"] for rd in delivered.values()}
    rejected = {r["seq"] for r in row["rejects"]}
    by_role = {delivered[k]["source"]: value for k, value in sites.items()}
    require(len(by_role) == len(delivered), "reused source on this trace")
    result = {}
    previous = None
    for frame in row["captures"]:
        seq = frame["seq"]
        obs = observed.get(seq, {})
        published = "published_at" in obs
        changed = previous is not None and frame["rgb"] != previous
        result[seq] = {
            "changed": changed,
            "forward": seq in spans,
            "cache": obs.get("reason") == "cache",
            "no_observation": not obs,
            "published": published,
            "live": published
            and not obs["signal_closing"]
            and obs["generation"] == obs["signal_generation"],
            "rejected": seq in rejected,
            "delivered": seq in delivered,
            "source": seq in sources,
            "changed_source": changed and seq in sources,
            "check_source": by_role.get(seq) == "check",
            "initial_source": by_role.get(seq) == "query",
            "discarded": bool(obs) and not published,
        }
        previous = frame["rgb"]
    return result


def counts(flags, frames):
    result = Counter(dict.fromkeys(next(iter(flags.values())), 0))
    for seq in frames:
        result.update(flags[seq])
    require(
        result["forward"] + result["cache"] + result["no_observation"] == len(frames)
        and result["published"] + result["discarded"] + result["no_observation"]
        == len(frames)
        and result["live"] <= result["published"]
        and result["changed_source"] <= min(result["changed"], result["source"])
        and result["check_source"] + result["initial_source"] <= result["source"]
        and result["source"] <= result["forward"]
        and result["delivered"] + result["rejected"] <= result["live"],
        "frame accounting mismatch",
    )
    return {"frames": len(frames), **result}
