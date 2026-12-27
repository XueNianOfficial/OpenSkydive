"""Post hoc host-clock decomposition on frozen pulse05, pulse06 and H records.

Read only the exact public archives already accepted by the original studies.
No stimulus is supplied to a proposal filter. No candidate issues an input.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..online import reader_study
from ..paired.evidence import digest, load, require
from ..paired.exposure import stamp_ns
from ..reencode import archive as pulse06
from ..transient import consumption_archive as pulse05
from ..transient.proposal_order import classify
from ..transient.report import timing
from .timeline import LIMIT, Timeline, proposals, summary


def frozen(raw, pin):
    require(digest(raw) == pin, "unrecognized historical archive")
    with gzip.open(raw, "rb") as stream:
        return json.loads(next(stream)), [json.loads(line) for line in stream]


def inside(stream, left, right):
    return [q for q in stream if left <= stamp_ns(q["decision"]["at"]) < right]


def decisions(row, sites, events):
    """First kept proposal in each window, plus a no-movement interval per run.

    'after' is an offline opportunity count: is there *any* eligible source
    starting after the first decision? It is not an online policy.
    """
    captures = row["captures"]
    clock = Timeline(captures)
    streams = proposals(clock, row["subscription"]["wakes"])
    changes = []
    for i, (w, e) in enumerate(zip(row["windows"], events, strict=True)):
        left, right = map(stamp_ns, (w["ack"], w["until"]))
        shot = clock.split(left)
        k = shot["seq"] - 1
        prev = sites[captures[k - 1]["rgb"]]["state"] if shot["in_flight"] else None
        first = sites[captures[k]["rgb"]]["state"]
        require(
            e["index"] == i
            and e["run"] == row["run"]
            and e["exposure_ns"] == right - left
            and e["busy"] is True
            and clock.end[k] < right
            and first == w["state"],
            "historical first capture failed window or pixel check",
        )

        records = inside(streams["all"], left, right)
        strict = e["strict_downstream"]["consumed"]
        actual = [q for q in records if classify(row, w, q, sites) == "strict"]
        require(
            len(records) == e["routes"]["proposals"]
            and bool(actual) == (strict is not None)
            and (
                not actual
                or (
                    actual[0]["seq"] == strict["seq"]
                    and stamp_ns(actual[0]["decision"]["at"]) - left == strict["ns"]
                )
            ),
            "first strict localization differs from original study",
        )
        status = {}
        for policy, stream in streams.items():
            chosen = next(iter(inside(stream, left, right)), None)
            label = classify(row, w, chosen, sites)
            status[policy] = {
                "label": label,
                "timely": label == "strict"
                and stamp_ns(chosen["decision"]["at"]) - left < LIMIT,
            }
        returned = after = None
        if records:
            first_at = stamp_ns(records[0]["decision"]["at"])
            returned = next(
                (
                    clock.end[j] - left
                    for j in range(k, len(captures))
                    if first_at < clock.start[j]
                    and clock.end[j] < right
                    and sites[captures[j]["rgb"]]["state"] == w["state"]
                ),
                None,
            )
            after = next(
                (
                    stamp_ns(q["decision"]["at"]) - left
                    for q in actual
                    if clock.start[q["source"] - 1] > first_at
                ),
                None,
            )
            require(
                after is None or (returned is not None and returned <= after),
                "missing post-proposal source",
            )
        changes.append(
            {
                "capture": shot,
                "crossing_current": prev == first,
                "strict_ns": strict["ns"] if strict else None,
                "returned_ns": returned,
                "after_ns": after,
                "first": status,
            }
        )
    # The same goal continues well beyond the 8th switch. A fixed interval
    # 200 ms later tests what each filter can emit on an unchanged screen.
    left = stamp_ns(row["windows"][-1]["until"]) + 200_000_000
    right = left + row["duration_ms"] * 1_000_000
    images = {f["rgb"] for f in captures if left <= stamp_ns(f["end"]) < right}
    require(
        right < stamp_ns(row["subscription"]["stop"])
        and row["windows"][-1]["state"] == 0
        and len(images) == 1
        and sites[next(iter(images))]["state"] == 0,
        "static probe outside stable interval",
    )
    static = {"ack": left / 1e6, "until": right / 1e6, "state": 0}
    return changes, {
        name: classify(
            row, static, next(iter(inside(stream, left, right)), None), sites
        )
        for name, stream in streams.items()
    }


def pulse(study):
    raw, report = study.paths()
    meta, rows = frozen(raw, study.RAW_PIN)
    require(digest(report) == study.REPORT_PIN, "historical scoring report changed")
    result = load(report)
    require(result["archive_sha256"] == study.RAW_PIN, "mismatched study")
    groups = defaultdict(list)
    stable = defaultdict(list)
    for row in rows:
        if row["role"] != "C":
            continue
        key = f"{row.get('arm', row['mode'])}-{row['duration_ms']}"
        sites = meta["pixels"][str(row["seed"])]
        events, static = decisions(row, sites, result["events"][row["run"]])
        groups[key].extend(events)
        stable[key].append(static)
    out = {}
    for key, group in sorted(groups.items()):
        first = {}
        for name in group[0]["first"]:
            values = [d["first"][name] for d in group]
            first[name] = {
                "changes": dict(Counter(q["label"] for q in values)),
                "strict_under_30": sum(q["timely"] for q in values),
                "static": dict(Counter(q[name] for q in stable[key])),
            }
        out[key] = {
            **summary([d["capture"] for d in group]),
            "crossing_already_current": sum(d["crossing_current"] for d in group),
            "strict": timing([d["strict_ns"] for d in group]),
            "capture_started_after_first_proposal": timing(
                [d["returned_ns"] for d in group]
            ),
            "strict_source_after_first_proposal": timing(
                [d["after_ns"] for d in group]
            ),
            "first_retained": first,
        }
    return out


def queries(row):
    frames = row["captures"]
    clock = Timeline(frames)
    obs = {o["seq"]: o for o in row["readings"]}
    reads = {r["seq"]: r for r in row["reads"]}
    for q in row["queries"]:
        a = stamp_ns(q["start"])
        rd = reads[q["initial_seq"]]
        seq = rd["source"]
        prior = obs.get(seq - 1)
        item = clock.split(a)
        require(
            prior is not None
            and seq == item["seq"]
            and prior["reason"] != "cache"
            and obs[seq]["reason"] != "cache"
            and stamp_ns(rd["after"]) == a
            and max(stamp_ns(prior["end"]), clock.end[seq - 1])
            <= stamp_ns(obs[seq]["start"])
            and q["first_action"] < q["action_end"],
            "unexpected H query path",
        )
        issue = stamp_ns(row["actions"][q["first_action"]]["issue"])
        require(issue >= stamp_ns(rd["end"]) >= clock.end[seq - 1], "reversed H clocks")
        yield {
            "capture": item,
            "same_rgb": frames[seq - 2]["rgb"] == frames[seq - 1]["rgb"],
            "prior_starts_after_query": stamp_ns(prior["start"]) > a,
            "prior_finishes_after_query": stamp_ns(prior["end"]) > a,
            "prior_ends_by_return": stamp_ns(prior["end"]) <= clock.end[seq - 1],
            "queue": stamp_ns(obs[seq]["start"]) - clock.end[seq - 1],
            "query_to_issue": issue - a,
            "capture_start_to_issue": issue - clock.start[seq - 1],
        }


def memory():
    require(digest(reader_study.PROOF) == reader_study.PROOF_DIGEST, "wrong H receipts")
    proof = load(reader_study.PROOF)
    samples = []
    for name, (arm, _) in reader_study.DESIGN.items():
        if arm != "H":
            continue
        meta, rows = frozen(
            reader_study.ARCHIVE / (name + ".jsonl.gz"),
            proof["archives"][name][".jsonl.gz"],
        )
        reader_study.verify_selection(name, meta, rows, proof["processes"][name])
        samples.extend(item for row in rows for item in queries(row))
    return {
        **summary([s["capture"] for s in samples]),
        **{
            key: sum(s[key] for s in samples)
            for key in (
                "same_rgb",
                "prior_starts_after_query",
                "prior_finishes_after_query",
                "prior_ends_by_return",
            )
        },
        **{
            key: timing([s[key] for s in samples])
            for key in ("queue", "query_to_issue", "capture_start_to_issue")
        },
    }


def analyze():
    return {
        "post_hoc": True,
        "pulse05": pulse(pulse05),
        "pulse06": pulse(pulse06),
        "reader_H": memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    data = analyze()
    if args.verify:
        require(
            json.dumps(load(args.verify), sort_keys=True)
            == json.dumps(data, sort_keys=True),
            "historical diagnostic mismatch",
        )
        print("verified", args.verify)
    else:
        print(json.dumps(data, indent=2))
