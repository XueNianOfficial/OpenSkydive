"""Offline action/capture joins for the already audited reader-page evidence."""

from collections import Counter

from ..online.publication_study import sources
from ..page_study import plan
from ..paired.evidence import require
from ..paired.exposure import stamp_ns as ns
from ..relay import APPS

TAGS = (
    "during",
    "cross_issue",
    "cross_sent",
    "first_during",
    "last_complete",
    "last_return",
    "first_after",
)


def selected(frames, issue, sent):
    """Keep selection order, including empty groups. Do not book one capture twice."""
    require(
        type(issue) is type(sent) is int and 0 <= issue <= sent,
        "reversed dispatch or invalid clock",
    )
    during = []
    complete = []
    prior = []
    crossing = []
    returned = None
    after = None
    prev = 0
    for seq, (s, t) in enumerate(frames, 1):
        require(type(s) is type(t) is int and prev <= s <= t, "non-serial frame clock")
        prev = t
        if issue <= s < sent:
            during.append(seq)
            if t <= sent:
                complete.append(seq)
        if s < issue < t:
            prior.append(seq)
        if s < sent < t:
            crossing.append(seq)
        if t <= sent:
            returned = seq
        if after is None and sent <= s:
            after = seq
    return {
        "during": during,
        "cross_issue": prior,
        "cross_sent": crossing,
        "first_during": during[:1],
        "last_complete": complete[-1:],
        "last_return": [] if returned is None else [returned],
        "first_after": [] if after is None else [after],
    }


def relation(rgb, b, v):
    if b == rgb:
        return "both" if rgb == v else "before_only"
    return "verified_only" if rgb == v else "neither"


def delta(t, origin):
    return None if t is None else t - origin


class Trace:
    """One historical episode; no current stream, predictions, actions or timestamps."""

    def __init__(self, row):
        self.row = row
        self.frames = [(ns(f["start"]), ns(f["end"])) for f in row["captures"]]
        self.rgb = [f["rgb"] for f in row["captures"]]
        self.by_seq = {o["seq"]: o for o in row["readings"]}
        self.reads = {r["seq"]: r for r in row["reads"]}
        self.rejects = Counter(r["seq"] for r in row["rejects"])
        self.cpu = sources(row)
        checks = [
            (i, c["seq"]) for i, a in enumerate(row["actions"]) for c in a["checks"]
        ]
        self.effects = dict(zip(checks, row["effects"], strict=True))
        require(
            all(type(f["seq"]) is int for f in row["captures"])
            and [f["seq"] for f in row["captures"]]
            == list(range(1, len(self.frames) + 1))
            and len(self.by_seq) == len(row["readings"])
            and len(self.reads) == len(row["reads"])
            and self.reads.keys() <= self.by_seq.keys()
            and len(self.effects) == len(checks),
            "ambiguous historical frame",
        )

    def picture(self, seq, issue, sent):
        require(type(seq) is int and 1 <= seq <= len(self.frames), "unknown capture")
        start, end = self.frames[seq - 1]
        o = self.by_seq.get(seq)
        rd = self.reads.get(seq)
        key = self.rgb[seq - 1]
        view = None
        published = None
        if o is not None:
            source = o["source"]
            cached = o["reason"] == "cache"
            require(
                type(source) is int
                and 1 <= source <= seq
                and (source != seq) == cached
                and (seq in self.cpu) != cached
                and source in self.cpu
                and self.by_seq[source]["reason"] != "cache"
                and self.by_seq[source]["source"] == source
                and self.by_seq[source]["generation"] == o["generation"]
                and ns(o["source_start"]) == self.frames[source - 1][0],
                "unbound cached image or original",
            )
            interval = [ns(self.cpu[source][k]) for k in ("start", "end")]
            require(
                ns(self.by_seq[source]["start"])
                <= interval[0]
                <= interval[1]
                <= ns(self.by_seq[source]["end"])
                and end <= ns(o["start"]) <= ns(o["end"]),
                "invalid source forward interval",
            )
            if "published_at" in o:
                published = ns(o["published_at"])
                require(
                    ns(o["end"])
                    <= published
                    <= ns(self.row["producer_end"]["closing_at"])
                    and o["signal_closing"] is False
                    and seq not in self.row["producer_end"]["unpublished"]
                    and o["generation"] <= o["signal_generation"],
                    "invalid publication clock",
                )
            else:
                require(
                    seq in self.row["producer_end"]["unpublished"]
                    and not cached
                    and ns(o["start"])
                    <= ns(self.row["producer_end"]["closing_at"])
                    <= ns(o["end"])
                    and "signal_generation" not in o
                    and "signal_closing" not in o,
                    "unbound discard",
                )
            consumed = ns(rd["end"]) if rd else None
            if rd:
                require(
                    published is not None
                    and published
                    <= consumed
                    <= ns(self.row["producer_end"]["closing_at"])
                    and rd["source"] == source
                    and o["signal_generation"] == o["generation"] == rd["generation"]
                    and rd["min_seq"] < source
                    and ns(rd["after"]) <= ns(rd["boundary"]) <= ns(o["source_start"])
                    and not o["signal_closing"],
                    "invalid consumption",
                )
            view = {
                "cached": cached,
                "reason": o["reason"],
                "source": source,
                "source_rgb": self.rgb[source - 1],
                "source_start": ns(o["source_start"]),
                "source_reader": interval,
                "generation": o["generation"],
                "signal_generation": o.get("signal_generation"),
                "closing": o.get("signal_closing"),
                "entry_version": o["version_at_entry"],
                "entry_seq": o["entry_seq"],
                "entered": ns(o["entry"]),
                "start": ns(o["start"]),
                "end": ns(o["end"]),
                "reader": None if cached else interval,
                "published": published,
                "read": consumed,
                "read_boundary": ns(rd["boundary"]) if rd else None,
                "read_min_seq": rd["min_seq"] if rd else None,
                "rejects": self.rejects[seq],
            }
        else:
            require(rd is None and not self.rejects[seq], "read skipped frame")
        return {
            "seq": seq,
            "rgb": key,
            "start": start,
            "end": end,
            "view": view,
            **{
                k: [start - t, end - t, delta(published, t)]
                for k, t in (("from_issue", issue), ("from_sent", sent))
            },
        }

    def action(self, index, q, job, event):
        r = self.row
        act = r["actions"][index]
        goal, kind = act["goal"], act["kind"]
        require(
            type(q["proposal"]) is int
            and 0 <= q["proposal"] < len(APPS)
            and goal == APPS[q["proposal"]]
            and kind in ("open", "page")
            and job["opens"] == [goal]
            and len(act["checks"]) == 1,
            "unexpected navigation",
        )
        check = act["checks"][0]
        issue, sent = ns(act["issue"]), ns(act["sent"])
        left, right = r["boundaries"][2 * index : 2 * index + 2]
        start = ns(q["start"])
        b, v = act["seq"], check["seq"]
        before, verification = [self.picture(k, issue, sent) for k in (b, v)]
        br, vr = before["view"], verification["view"]
        effect = self.effects.get((index, v))
        require(
            effect is not None
            and check["verdict"] == "accept"
            and effect["verdict"] == "accept"
            and check["raw"] == effect["raw"]
            and br is not None
            and vr is not None
            and br["read"] is not None
            and vr["read"] is not None
            and left["phase"] == "issue"
            and right["phase"] == "sent"
            and left["version"] == right["version"] == act["version"] == q["version"]
            and ns(left["at"]) == issue
            and ns(right["at"]) == sent
            and br["generation"]
            < left["generation"]
            < right["generation"]
            <= vr["generation"]
            and br["source"] == b
            and vr["source"] == v
            and vr["read_min_seq"] == b
            and start
            <= before["start"]
            <= before["end"]
            <= br["published"]
            <= br["read"]
            <= issue
            <= sent
            and sent
            == ns(self.reads[v]["after"])
            <= ns(self.reads[v]["boundary"])
            <= verification["start"]
            and verification["start"]
            <= verification["end"]
            <= vr["published"]
            <= vr["read"]
            <= ns(effect["start"])
            <= ns(effect["end"])
            <= ns(check["at"])
            <= ns(q["end"])
            and set(event) == {"window", "event", "outcome"}
            and event["outcome"] == "applied"
            and event["event"] == (goal if kind == "open" else ">"),
            "unbound action, source, check or page result",
        )
        groups = selected(self.frames, issue, sent)
        used = sorted({seq for seqs in groups.values() for seq in seqs})
        images = []
        for seq in used:
            x = self.picture(seq, issue, sent)
            x["relation"] = relation(x["rgb"], before["rgb"], verification["rgb"])
            x["tags"] = [k for k in TAGS if seq in groups[k]]
            images.append(x)
        return {
            "action": index,
            "kind": kind,
            "goal": goal,
            "input": act["input"],
            "version": act["version"],
            "event": event,
            "visits": job["opens"],
            "query_start": start,
            "issue": issue,
            "sent": sent,
            "issue_generation": left["generation"],
            "sent_generation": right["generation"],
            "effect": [ns(effect["start"]), ns(effect["end"])],
            "before": before,
            "verified": verification,
            "accepted": ns(check["at"]),
            "original_probabilities": check["raw"],
            "groups": groups,
            "images": images,
        }


def actions(batches):
    rows = []
    table = {}
    require(list(batches) == list(plan.DESIGN), "unregistered batches or order")
    for name, (meta, sessions, scores) in batches.items():
        wave, offset, arm = plan.DESIGN[name]
        for r in sessions:
            trace = Trace(r)
            layout = r["schedule"]["seed"]
            run = r["run"]
            require(layout == 416315 + offset, "different layout")
            seen = set()
            for i, q in enumerate(r["queries"]):
                job, position = divmod(i, 2)
                outcome = r["outcomes"][job]["queries"][position]
                indices = range(q["first_action"], q["action_end"])
                require(
                    outcome["index"] == i
                    and scores["runs"][run]["jobs"][job]["navigation"][position]
                    and len(indices) in (1, 2)
                    and outcome["opens"] == [APPS[q["proposal"]]],
                    "wrong historical outcome",
                )
                for k, (index, event) in enumerate(
                    zip(indices, outcome["events"], strict=True)
                ):
                    key = (wave, layout, run, job, position, k)
                    data = trace.action(index, q, outcome, event)
                    require(
                        data["kind"] == ("open" if k == len(indices) - 1 else "page")
                        and index not in seen
                        and arm not in table.setdefault(key, {}),
                        "duplicate action",
                    )
                    seen.add(index)
                    table[key][arm] = [
                        data[x] for x in ("kind", "goal", "input", "event", "visits")
                    ]
                    rows.append({"batch": name, "arm": arm, "key": list(key), **data})
            require(
                seen == {i for i, a in enumerate(r["actions"]) if a["kind"] != "save"},
                "unaccounted action",
            )
    require(
        len(table) == 692
        and len(rows) == 1384
        and all(set(v) == {"H", "P4"} and v["H"] == v["P4"] for v in table.values())
        and Counter(x["kind"] for x in rows) == {"open": 1056, "page": 328},
        "unmatched H/P4 navigation",
    )
    return rows
