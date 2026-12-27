"""Trace each actual navigation, including superseded proposals and the final read."""

from bisect import bisect_left
from collections import Counter

from ..capture_study.verification import intervals
from ..online.publication_study import sources
from ..paired.evidence import require
from ..paired.exposure import stamp_ns as ns

READ = (
    "wait_capture",
    "capture",
    "queue",
    "before_reader",
    "reader",
    "after_reader",
    "publication",
    "reuse",
    "published_to_read",
)
EVENTS = (
    "capture_start",
    "capture_end",
    "prediction",
    "publication",
    "read",
    "proposal",
    "ready",
    "first_issue",
    "open_issue",
    "open_return",
    "verified_open",
    "query_end",
)


def until(origin, value):
    if value is None:
        return None
    require(value >= origin, "event before its origin")
    return value - origin


class Path:
    """Work in integer nanoseconds after the original trace and publication audits."""

    def __init__(self, row):
        self.row = row
        self.starts = [ns(f["start"]) for f in row["captures"]]
        self.ends = [ns(f["end"]) for f in row["captures"]]
        self.rgb = [f["rgb"] for f in row["captures"]]
        self.obs = {r["seq"]: r for r in row["readings"]}
        self.reads = {r["seq"]: r for r in row["reads"]}
        self.spans = sources(row)
        checks = [c for a in row["actions"] for c in a["checks"]]
        self.effects = {
            c["seq"]: v for c, v in zip(checks, row["effects"], strict=True)
        }
        require(
            len(self.effects) == len(checks)
            and len(self.reads) == len(row["reads"])
            and self.starts == sorted(self.starts),
            "ambiguous read, check or source",
        )

    def reading(self, seq, origin):
        rd = self.reads[seq]
        source = rd["source"]
        j = source - 1
        src, delivered = self.obs[source], self.obs[seq]
        span = self.spans[source]
        require(
            src["seq"] == src["source"] == delivered["source"]
            and src["reason"] != "cache"
            and source <= seq
            and (source == seq) == (delivered["reason"] != "cache")
            and src["generation"] == delivered["generation"] == rd["generation"]
            and not src["signal_closing"]
            and not delivered["signal_closing"]
            and origin <= ns(rd["after"]) <= ns(rd["boundary"]) <= self.starts[j],
            "ineligible original or delivered frame",
        )
        first = bisect_left(self.starts, origin)
        # A WAIT keeps the original sent time while raising min_seq. Report both
        # the post-return count and the narrower time/sequence-eligible count.
        qualified = max(rd["min_seq"], bisect_left(self.starts, ns(rd["boundary"])))
        require(first <= qualified <= j, "missing qualified frame")
        times = [
            origin,
            self.starts[j],
            self.ends[j],
            ns(src["start"]),
            ns(span["start"]),
            ns(span["end"]),
            ns(src["end"]),
            ns(src["published_at"]),
            ns(delivered["published_at"]),
            ns(rd["end"]),
        ]
        detail = intervals(READ, times)
        return {
            "source": source,
            "seq": seq,
            "eligible": first + 1,
            "skipped": j - first,
            "boundary_eligible": qualified + 1,
            "boundary_skipped": j - qualified,
            "boundary_rgb_equal": self.rgb[qualified] == self.rgb[j],
            "prior_in_flight": first > 0 and self.ends[first - 1] > origin,
            "first_rgb_equal": self.rgb[first] == self.rgb[j],
            "delivered_rgb_equal": self.rgb[seq - 1] == self.rgb[j],
            "first_capture_end": self.ends[first],
            "origin": origin,
            "end": times[-1],
            "stages": detail,
        }

    def action(self, action):
        """Use the sent boundary for every retry. Overlapping waits stay separate."""
        issue, sent = ns(action["issue"]), ns(action["sent"])
        checks = []
        for check in action["checks"]:
            seq = check["seq"]
            read = self.reading(seq, sent)
            effect = self.effects[seq]
            at = ns(check["at"])
            stages = intervals(
                ("to_effect", "effect", "after_effect"),
                [read["end"], ns(effect["start"]), ns(effect["end"]), at],
            )
            parts = {
                "issue_to_return": sent - issue,
                **read["stages"],
                **stages,
            }
            require(
                issue <= sent
                and ns(self.reads[seq]["after"]) == sent
                and effect["raw"] == check["raw"]
                and sum(parts.values()) == at - issue,
                "incomplete action timing",
            )
            checks.append(
                {"at": at, "verdict": check["verdict"], "read": read, "parts": parts}
            )
        return {
            "kind": action["kind"],
            "seq": action["seq"],
            "issue": issue,
            "sent": sent,
            "checks": checks,
        }

    def query(self, i, score):
        r = self.row
        q = r["queries"][i]
        job, pos = divmod(i, 2)
        start = ns(q["start"])
        initial = self.reading(q["initial_seq"], start)
        origin = initial["source"]
        proposal = r["commands"][q["first_command"]]
        actions = [
            self.action(a) for a in r["actions"][q["first_action"] : q["action_end"]]
        ]
        candidate = r["commands"][q["command"]]
        switched = q["command"] != q["first_command"]
        reread = switched or q["displaced"]
        require(
            proposal["seq"] == initial["seq"]
            and ns(self.reads[initial["seq"]]["after"]) == start
            and initial["end"] <= ns(proposal["start"]) <= ns(proposal["end"])
            and switched == (pos == 0 and score["condition"] == "after_wait")
            and q["displaced"] == (pos == 0 and score["condition"] == "at_receipt"),
            "unexpected initial proposal or re-read",
        )
        before = Counter(initial["stages"])
        reads = [initial]
        revision = None
        if reread:
            active = [
                a
                for a in r["attempts"]
                if a["kind"] == "navigate"
                and a["owner"] == q["version"]
                and a["reason"] == "ready"
                and ns(proposal["end"]) <= ns(a["at"]) <= ns(q["ready"])
            ]
            require(len(active) == 1, "missing replacement eligibility")
            seq = active[0]["seq"]
            after = ns(self.reads[seq]["after"])
            require(after >= ns(proposal["end"]), "replacement before first proposal")
            later = self.reading(seq, after)
            reads.append(later)
            before.update(later["stages"])
            if switched:
                request = r["requests"][q["version"] - 1]
                revision = ns(request["submitted_at"])
                require(
                    candidate["purpose"] == request["purpose"] == "change_before_click"
                    and candidate["seq"] == seq
                    and ns(proposal["end"]) <= revision <= after
                    and later["end"] <= ns(candidate["start"]),
                    "missing replacement command",
                )
        issue = actions[0]["issue"] if actions else None
        first = actions[0]["kind"] if actions else "missing"
        opens = [a for a in actions if a["kind"] == "open"]
        accept = next(
            (c["at"] for a in opens for c in a["checks"] if c["verdict"] == "accept"),
            None,
        )
        end = ns(q["end"])
        require(
            reads[-1]["end"] <= ns(q["ready"]) <= end
            and (not actions or actions[0]["seq"] == reads[-1]["seq"])
            and (issue is None or ns(q["ready"]) <= issue),
            "initial dispatch not bound to final read",
        )
        before["policy"] = sum(
            ns(c["end"]) - ns(c["start"])
            for c in ([proposal, candidate] if switched else [proposal])
        )
        before["other_decision"] = (issue or end) - start - sum(before.values())
        require(min(before.values()) >= 0, "overlapping decision stages")
        total = before.copy()
        previous = issue
        accepted_parts = None
        for a in actions:
            require(a["checks"] and previous <= a["issue"], "overlapping actions")
            total["between_actions"] += a["issue"] - previous
            final = a["checks"][-1]
            total.update(final["parts"])
            previous = final["at"]
            require(sum(total.values()) == previous - start, "incomplete action path")
            if previous == accept:
                accepted_parts = dict(total)
        require(
            (accept is None) == (accepted_parts is None)
            and (previous is None or previous <= end),
            "missing or late terminal action",
        )
        stamps = (
            self.starts[origin - 1],
            self.ends[origin - 1],
            ns(self.obs[origin]["end"]),
            ns(self.obs[origin]["published_at"]),
            initial["end"],
            ns(proposal["end"]),
            ns(q["ready"]),
            issue,
            opens[0]["issue"] if opens else None,
            opens[0]["sent"] if opens else None,
            accept,
            end,
        )
        clocks = [v for v in stamps if v is not None]
        require(sorted(clocks) == clocks, "reversed query clock")
        return {
            "run": r["run"],
            "job": job,
            "position": pos,
            "condition": score["condition"],
            "correct": score["navigation"][pos],
            "first": first,
            "route": [a["kind"] for a in actions],
            "reread": reread,
            "switched": switched,
            "displaced": q["displaced"],
            "reads": reads,
            "actions": actions,
            "revision": revision,
            "revision_issue": until(revision, issue) if switched else None,
            "revision_accept": until(revision, accept) if switched else None,
            "from_query": dict(
                zip(EVENTS, (until(start, t) for t in stamps), strict=True)
            ),
            "first_parts": dict(before) if issue is not None else None,
            "accepted_parts": accepted_parts,
            "identity": {
                "source": self.rgb[origin - 1],
                "delivered": self.rgb[initial["seq"] - 1],
                "event": proposal["event"],
                "scores": self.obs[origin]["scores"],
                "cells": self.obs[origin]["cells"],
                "logits": proposal["logits"],
                "first_proposal": proposal["proposal"],
                "selected": q["proposal"],
                "opens": r["outcomes"][job]["queries"][pos]["opens"],
            },
        }
