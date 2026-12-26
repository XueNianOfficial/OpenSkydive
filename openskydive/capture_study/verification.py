"""Post hoc decomposition of accepted navigations from the sealed Reader study.

Use actual reads at query, replacement and verification boundaries. Sum only
non-overlapping segments. Subtraction below is a fixed-clock diagnostic and
must not be interpreted as the timing of a new action or model.
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from statistics import median

from ..duplex.device_overlap_audit import typed_equal
from ..online import reader_study
from ..online.publication_study import sources
from ..paired import ROOT
from ..paired.evidence import digest, load, require
from ..paired.exposure import stamp_ns
from ..transient.report import timing
from .timeline import Timeline

REPORT = ROOT / "research/capture/verification.json"
REPORT_SHA = "ca385b318dee761af76c5a4de54423e5cce83064cda02fc0adb6ebfeca7950c3"
PARTS = (
    "wait",
    "capture",
    "queue",
    "before_forward",
    "reader",
    "after_forward",
    "publish",
    "to_read",
)


def intervals(names, clocks):
    require(
        len(set(names)) == len(names)
        and len(clocks) == len(names) + 1
        and all(type(c) is int and c >= 0 for c in clocks)
        and clocks == sorted(clocks),
        "overlap or missing navigation clock",
    )
    return dict(zip(names, (b - a for a, b in pairwise(clocks)), strict=True))


class Navigation:
    """Require a fresh non-cached source for every navigation read in this cohort."""

    def __init__(self, row):
        self.frames = Timeline(row["captures"])
        self.rgb = [f["rgb"] for f in row["captures"]]
        self.reads = {r["seq"]: r for r in row["reads"]}
        self.predictions = {o["seq"]: o for o in row["readings"]}
        self.spans = sources(row)
        self.effects = {
            c["seq"]: e
            for c, e in zip(
                (c for a in row["actions"] for c in a["checks"]),
                row["effects"],
                strict=True,
            )
        }
        require(
            len(self.effects) == len(row["effects"])
            and len(self.reads) == len(row["reads"])
            and len(self.predictions) == len(row["readings"]),
            "non-unique read",
        )

    def reading(self, seq, origin):
        require(type(seq) is int and seq in self.reads, "missing navigation read")
        rd = self.reads[seq]
        source = rd["source"]
        require(
            type(source) is int
            and 1 <= source <= seq <= len(self.frames.start)
            and source in self.predictions
            and source in self.spans,
            "unavailable source",
        )
        obs = self.predictions[source]
        k = source - 1
        require(
            source == seq == obs["seq"] == obs["source"]
            and obs["reason"] != "cache"
            and obs["signal_closing"] is False
            and rd["generation"] == obs["generation"] == obs["signal_generation"]
            and origin
            == stamp_ns(rd["after"])
            <= stamp_ns(rd["boundary"])
            <= self.frames.start[k]
            and self.frames.start[k] == stamp_ns(obs["source_start"])
            and origin <= stamp_ns(rd["start"]) <= stamp_ns(rd["end"]),
            "unsupported navigation source",
        )
        span = self.spans[source]
        returned = stamp_ns(rd["end"])
        times = [
            origin,
            self.frames.start[k],
            self.frames.end[k],
            stamp_ns(obs["start"]),
            stamp_ns(span["start"]),
            stamp_ns(span["end"]),
            stamp_ns(obs["end"]),
            stamp_ns(obs["published_at"]),
            returned,
        ]
        eligible = self.frames.split(origin)
        detail = intervals(PARTS, times)
        return {
            "source": source,
            "origin": origin,
            "end": returned,
            "skipped": source - eligible["seq"],
            "in_flight": eligible["in_flight"],
            "parts": detail,
        }

    def verification_source(self, v):
        """Compare the in-flight frame, the first eligible frame and the one used."""
        eligible = v["source"] - v["skipped"]
        require(eligible > 1 and v["skipped"] >= 0, "unknown post-action boundary")
        prior = eligible - 1
        p = self.predictions.get(prior)
        span = self.spans.get(prior)
        end = self.frames.end[eligible - 1]
        active = bool(span and stamp_ns(span["start"]) <= end < stamp_ns(span["end"]))
        encoding = bool(p and span and stamp_ns(p["start"]) <= end < stamp_ns(p["end"]))
        return {
            "first_eligible": eligible,
            "used": v["source"],
            "in_flight": v["in_flight"],
            "previous_rgb_matches_used": self.rgb[prior - 1]
            == self.rgb[v["source"] - 1],
            "first_rgb_matches_used": self.rgb[eligible - 1]
            == self.rgb[v["source"] - 1],
            "first_missing_in_readings": eligible not in self.predictions,
            "prior_encoding_at_first_return": encoding,
            "prior_forward_at_first_return": active,
            "prior_encoding_started_after_sent": bool(
                p and span and stamp_ns(p["start"]) >= v["origin"]
            ),
            "prior_encoding_at_used_return": bool(
                p
                and span
                and stamp_ns(p["start"])
                <= self.frames.end[v["source"] - 1]
                < stamp_ns(p["end"])
            ),
            "sent_to_first_rgb": end - v["origin"],
            "first_to_used_rgb": self.frames.end[v["source"] - 1] - end,
        }

    def action(self, act):
        require(
            len(act["checks"]) == 1 and act["checks"][0]["verdict"] == "accept",
            "not a single accepted navigation check",
        )
        c = act["checks"][0]
        sent = stamp_ns(act["sent"])
        v = self.reading(c["seq"], sent)
        effect = self.effects[c["seq"]]
        require(
            v["source"] > act["seq"]
            and self.reads[v["source"]]["min_seq"] == act["seq"]
            and effect["raw"] == c["raw"]
            and effect["verdict"] == "accept",
            "wrong Effect binding",
        )
        accepted = stamp_ns(c["at"])
        detail = intervals(
            ("to_effect", "effect", "to_accept"),
            [v["end"], stamp_ns(effect["start"]), stamp_ns(effect["end"]), accepted],
        )
        t = stamp_ns(act["issue"])
        require(t <= sent, "reversed dispatch clock")
        return {
            "issue": t,
            "sent": sent,
            "accepted": accepted,
            "read": v,
            "source_comparison": self.verification_source(v),
            "parts": {"issue_to_sent": sent - t, **v["parts"], **detail},
        }


def decompose(row):
    path = Navigation(row)
    for i, q in enumerate(row["queries"]):
        start = stamp_ns(q["start"])
        first = path.reading(q["initial_seq"], start)
        actions = row["actions"][q["first_action"] : q["action_end"]]
        route = [a["kind"] for a in actions]
        require(route in (["open"], ["page", "open"]), "different navigation route")
        actor = actions[0]
        proposal = row["commands"][q["first_command"]]
        initial = stamp_ns(proposal["end"])
        issue = stamp_ns(actor["issue"])
        condition = row["schedule"]["jobs"][i // 2]["condition"]
        switched = q["command"] != q["first_command"]
        require(
            first["end"] <= stamp_ns(proposal["start"]) <= initial <= issue
            and actor["version"] == q["version"]
            and proposal["seq"] == q["initial_seq"]
            and switched == (i % 2 == 0 and condition == "after_wait")
            and q["displaced"] is (i % 2 == 0 and condition == "at_receipt"),
            "invalid first dispatch",
        )
        reads = [first]
        revision = None
        if q["displaced"] or switched:
            later = stamp_ns(path.reads[actor["seq"]]["after"])
            require(initial <= later, "overlap with first proposal")
            reads.append(path.reading(actor["seq"], later))
            if switched:
                request = row["requests"][q["version"] - 1]
                replacement = row["commands"][q["command"]]
                revision = stamp_ns(request["submitted_at"])
                require(
                    request["purpose"]
                    == replacement["purpose"]
                    == "change_before_click"
                    and proposal["version"] + 1
                    == request["version"]
                    == replacement["version"]
                    == q["version"]
                    and replacement["seq"] == actor["seq"]
                    and initial
                    <= revision
                    <= stamp_ns(request["registered_at"])
                    <= later
                    and reads[-1]["end"]
                    <= stamp_ns(replacement["start"])
                    <= stamp_ns(replacement["end"])
                    <= issue,
                    "unbound revision",
                )
        require(
            reads[-1]["source"] == actor["seq"] and reads[-1]["end"] <= issue,
            "unbound action",
        )
        outside_reads = issue - start - sum(x["end"] - x["origin"] for x in reads)
        page = None
        if route[0] == "page":
            page = path.action(actor)
            require(page["read"]["source"] == actions[-1]["seq"], "unbound next page")
        op = path.action(actions[-1])
        require(
            (page is None or page["accepted"] <= op["issue"])
            and op["accepted"] <= stamp_ns(q["end"]),
            "verification order",
        )
        initial_work = Counter()
        for v in reads:
            initial_work.update(v["parts"])
        initial_work["outside_reads"] = outside_reads
        require(
            min(initial_work.values()) >= 0
            and sum(initial_work.values()) == issue - start,
            "initial split",
        )
        total = initial_work.copy()
        if page:
            total.update(page["parts"])
            total["outside_reads"] += op["issue"] - page["accepted"]
            reads.append(page["read"])
        total.update(op["parts"])
        reads.append(op["read"])
        duration = op["accepted"] - start
        require(
            sum(total.values()) == duration and all(v["skipped"] >= 0 for v in reads),
            "navigation split",
        )
        yield {
            "run": row["run"],
            "index": i,
            "first": route[0],
            "condition": condition,
            "switched": switched,
            "displaced": q["displaced"],
            "revision": None
            if revision is None
            else {
                "to_issue": issue - revision,
                "to_open": op["issue"] - revision,
                "to_accept": op["accepted"] - revision,
            },
            "reread": len(reads) > len(actions) + 1,
            "initial_seq": first["source"],
            "verified_seq": op["read"]["source"],
            "verification_in_flight": op["read"]["in_flight"],
            "verification_skipped": op["read"]["skipped"],
            "page_skipped": page["read"]["skipped"] if page else None,
            "page_in_flight": page["read"]["in_flight"] if page else None,
            "source_comparisons": [a["source_comparison"] for a in (page, op) if a],
            "stages": {
                "query_to_issue": issue - start,
                "query_to_open": op["issue"] - start,
                "query_to_sent": op["sent"] - start,
                "query_to_accept": duration,
                "sent_to_accept": op["accepted"] - op["sent"],
                "open_to_accept": op["accepted"] - op["issue"],
                "after_verify_capture": op["accepted"]
                - path.frames.end[op["read"]["source"] - 1],
            },
            "initial": dict(initial_work),
            "page": page["parts"] if page else None,
            "open": op["parts"],
            "whole": dict(total),
            "fixed_residual": {
                "issue_without_wait": issue - start - initial_work["wait"],
                "issue_without_wait_capture": issue
                - start
                - initial_work["wait"]
                - initial_work["capture"],
                "accept_without_wait_capture": duration
                - total["wait"]
                - total["capture"],
                "accept_without_forward": duration - total["reader"],
                "accept_without_wait_capture_forward": duration
                - total["wait"]
                - total["capture"]
                - total["reader"],
                "accept_without_dispatch_interval": duration - total["issue_to_sent"],
            },
        }


def describe(samples):
    by_type = {}
    for group in ("stages", "initial", "open", "whole", "fixed_residual"):
        by_type[group] = {
            k: timing([x[group][k] for x in samples]) for k in samples[0][group]
        }
    return {
        "n": len(samples),
        "in_flight_at_sent": sum(x["verification_in_flight"] for x in samples),
        "skipped_after_sent": dict(
            sorted(Counter(str(x["verification_skipped"]) for x in samples).items())
        ),
        "page_in_flight_at_sent": sum(x["page_in_flight"] is True for x in samples),
        "skipped_after_page_sent": dict(
            sorted(
                Counter(
                    str(x["page_skipped"])
                    for x in samples
                    if x["page_skipped"] is not None
                ).items()
            )
        ),
        "rereads": sum(x["reread"] for x in samples),
        "page_first_count": sum(x["first"] == "page" for x in samples),
        "minimum_accept_ns": min(x["stages"]["query_to_accept"] for x in samples),
        "minimum_residual_ns": min(
            x["fixed_residual"]["accept_without_wait_capture"] for x in samples
        ),
        **by_type,
    }


def post_action(rows):
    """Counts per action, including pages. No resampling or source substitution."""
    data = [v for x in rows for v in x["source_comparisons"]]
    counts = {}
    for label, samples in (
        ("all", data),
        ("skipped", [v for v in data if v["first_eligible"] < v["used"]]),
    ):
        counts[label] = {
            "n": len(samples),
            **{
                k: sum(r[k] for r in samples)
                for k, b in data[0].items()
                if type(b) is bool
            },
            **{
                k: timing([r[k] for r in samples])
                for k in ("sent_to_first_rgb", "first_to_used_rgb")
            },
        }
    return counts


def analyze():
    require(
        digest(reader_study.PROOF) == reader_study.PROOF_DIGEST
        and digest(reader_study.STUDY) == reader_study.STUDY_DIGEST,
        "unexpected Reader proof",
    )
    records = reader_study.batches(load(reader_study.PROOF))
    prior = load(reader_study.STUDY)
    cells = defaultdict(dict)
    for name, rows in records.items():
        arm, _ = reader_study.DESIGN[name]
        for row in rows:
            for value in decompose(row):
                key = (value["run"], value["index"])
                require(key not in cells[arm], "duplicate query")
                cells[arm][key] = value
    groups = {}
    details = {}
    for arm, values in cells.items():
        samples = list(values.values())
        groups[arm] = {
            k: describe(subset)
            for k, subset in (
                ("all", samples),
                ("direct", [x for x in samples if x["first"] == "open"]),
                ("page_first", [x for x in samples if x["first"] == "page"]),
                ("reread", [x for x in samples if x["reread"]]),
                ("switched", [x for x in samples if x["switched"]]),
                ("displaced", [x for x in samples if x["displaced"]]),
                (
                    "single_read_direct",
                    [x for x in samples if not x["reread"] and x["first"] == "open"],
                ),
            )
        }
        changes = [v["revision"] for v in samples if v["revision"]]
        pages = [v["page"] for v in samples if v["page"]]
        details[arm] = {
            "post_action": post_action(samples),
            "revision": {k: timing([r[k] for r in changes]) for k in changes[0]},
            "page": {k: timing([r[k] for r in pages]) for k in pages[0]},
        }
        require(
            prior["arms"][arm]["clicks"] == len(values) == 264
            and groups[arm]["all"]["stages"]["query_to_issue"]["under_30_ms"]
            == prior["arms"][arm]["decisions"]["deadline_and_correct"],
            "original outcome mismatch",
        )
    h = cells["H"]
    contrasts = {}
    for name in ("A", "L"):
        other = cells[name]
        require(
            h.keys() == other.keys()
            and len(h) == 264
            and all(
                all(
                    h[k][field] == other[k][field]
                    for field in (
                        "condition",
                        "first",
                        "reread",
                        "switched",
                        "displaced",
                    )
                )
                for k in h
            ),
            "unmatched navigation",
        )
        contrasts["H-" + name] = {
            g: {
                stage: median([h[k][g][stage] - other[k][g][stage] for k in h]) / 1e6
                for stage in next(iter(h.values()))[g]
            }
            for g in ("stages", "open", "whole")
        }
    return {
        "post_hoc": True,
        "original_proof": reader_study.PROOF_DIGEST,
        "arms": groups,
        "details": details,
        "paired_median_difference_ms": contrasts,
        "examples_H": {
            key: fn(h.values(), key=lambda v: v["stages"]["query_to_accept"])
            for key, fn in (("fastest", min), ("slowest", max))
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    report = analyze()
    if args.verify:
        require(
            digest(REPORT) == REPORT_SHA and typed_equal(report, load(REPORT)),
            "verification report mismatch",
        )
        print(report["arms"]["H"]["all"]["stages"])
    else:
        print(json.dumps(report, indent=2))
