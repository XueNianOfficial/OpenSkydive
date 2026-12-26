"""Recompute the preregistered online receipt study, retaining both execution orders."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median

import torch

from ..paired.audit import latency
from ..paired.evidence import digest, load, require, run_path, write
from .archive import ARCHIVE, archived
from .diagnostics import breakdown, commits
from .models import cpu_models
from .perturb import ARMS, counts, perturb, verify_cases
from .placement import verify_placement
from .run import consumer_contract
from .score import report, timing
from .supervise import arguments

STUDY = ARCHIVE / "publication-study.json"
COPIES = ARCHIVE / "publication-perturbations.json"
PROCESSES = ARCHIVE / "publication-processes.json"
PROCESS_DIGEST = "0dc1e7fc1f3ef34f94423d8d4d5d83d46348f175e74b9c895d636f7e88d7db1d"
PROTOCOL = "6f1f45fbac3a0d3accbf45e66d585da11cd2b560"
COLLECTOR = "f608aa3f666eff00a1582a6e823fce3f5facf766"
SOURCES = "a52a0c6efa5d52554f19b70358a34256875768a61d41f69c401210e733da466d"
MODELS = "b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3"
ORDERS = {
    14: "5d21e54920fe07c3f41c46862d5403e2fb261ba6c81d9588620c00ba7326c423",
    15: "d45cc88337f190af5e6e18a5fbf02fbba7aee4273a0ed8796afaeac7acbd931d",
    16: "c61a29f4725289dc41f67f5c5d310f2497a0f9e2fd46b10cb8d32b5cd1c11815",
}
DESIGN = {
    "memory08": ("A", 14, False),
    "memory09": ("B", 14, False),
    "memory10": ("B", 15, False),
    "memory11": ("A", 15, False),
    "memory12": ("A", 16, True),
}
ARCHIVES = {
    "memory08": "a48c658d0cb1c1d4f170da6250cfe7dd199ff8088c3cbfdde0b6a801d5e9d880",
    "memory09": "b7e30e7c31238b1546b5592c073b4b31618f562d8f4ce306672cfce34e86e87b",
    "memory10": "c08b75b4ed4ec8abb10fcc981b4909d11d74d96c6c13888d0f748d3886934248",
    "memory11": "49eae7e44ea5b0864d3d3450a0cb372ed1421feec94b9c1cc814f1513b0dc3e8",
    "memory12": "240eba1ba1ae251ada1d8cc9b8528a9e7ff1cb2116bdb6d2c7c61bb017be6388",
}


def fingerprint(value):
    data = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(data.encode()).hexdigest()


def verify_selection(name, manifest):
    """A consistent rewrite of all local flags still cannot exchange A and B."""
    arm, offset, close = DESIGN[name]
    selected = consumer_contract(manifest)
    require(
        manifest.get("offset") == offset
        and manifest.get("pairs") == 1
        and manifest.get("close_in_reader") is close
        and manifest.get("trace_receipt_contract") is True
        and manifest.get("publication") is True
        and manifest.get("publication_lifecycle") is True
        and "reader_placement" in manifest
        and (selected["format"] if selected else None) == ARMS[arm]
        and fingerprint(manifest.get("order")) == ORDERS[offset]
        and fingerprint(manifest.get("sources")) == SOURCES
        and fingerprint(manifest.get("models")) == MODELS,
        "unexpected registered consumer, layout, code or models",
    )


def raw_digest(obj):
    # The original exclusive writer uses UTF-8, two-space indentation and LF.
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return hashlib.sha256(text.encode()).hexdigest()


def verify_process(name, meta, rows, receipt, prior=None):
    """Link the original outer-process records to the inner manifest and all JSON bytes."""
    arm, offset, probe = DESIGN[name]
    verify_selection(name, meta["manifest"])
    return verify_envelope(
        meta,
        rows,
        receipt,
        prior,
        collector=COLLECTOR,
        args=arguments(name, offset, arm == "A", probe),
        schema=ARMS[arm],
        probe=probe,
    )


def verify_envelope(meta, rows, receipt, prior, *, collector, args, schema, probe):
    """The study supplies an independently fixed command, revision and consumer."""
    manifest, post = meta["manifest"], meta["postflight"]
    require(
        type(receipt) is dict and set(receipt) == {"launch", "exit"},
        "incomplete process receipt",
    )
    launch, exit_record = receipt["launch"], receipt["exit"]
    require(
        type(launch) is type(exit_record) is dict
        and set(launch) == {"head", "start", "args", "threads", "cuda_mask_empty"}
        and set(exit_record) == {"head", "status", "end", "files"}
        and launch["head"] == exit_record["head"] == collector
        and launch["args"] == args
        and type(launch["threads"]) is int
        and launch["threads"] == 1
        and launch["cuda_mask_empty"] is True
        and type(exit_record["status"]) is int
        and exit_record["status"] == 0,
        "incomplete or mismatched process receipt",
    )
    times = [
        datetime.fromisoformat(v)
        for v in (
            launch["start"],
            manifest["started_utc"],
            post["ended_utc"],
            exit_record["end"],
        )
    ]
    require(
        all(t.tzinfo and not t.utcoffset() for t in times)
        and times[0] < times[1] < times[2] < times[3]
        and (prior is None or prior < times[0]),
        "unexpected batch order",
    )
    require(
        [r["run"] for r in rows] == [p["run"] for p in manifest["order"]],
        "missing or reordered sessions",
    )
    for row in rows:
        spans = row["timings"]["cpu_reader"]
        verify_placement(manifest, spans)
        require(
            len(spans) == sum(o["reason"] != "cache" for o in row["readings"]) > 0
            and row.get("format") == schema
            and ("close_probe" in row) == probe
            and "producer_end" in row
            and all(
                "receipt_publication_schema" in d
                and d["receipt_publication_schema"] == schema
                and d.get("live_producer_end") is False
                for tx in row["transactions"]
                if (d := tx["delivery"]) is not None
            ),
            "incomplete session sampling or receipt mode",
        )
    files = {
        "manifest.json": raw_digest(manifest),
        "postflight.json": raw_digest(post),
        **{r["run"] + ".json": raw_digest(r) for r in rows},
    }
    require(files == exit_record["files"], "process output bytes changed")
    return times[-1]


def batches(models=None, *, local=False):
    require(digest(PROCESSES) == PROCESS_DIGEST, "process evidence changed")
    receipts = load(PROCESSES)
    require(list(receipts) == list(DESIGN), "missing or reordered processes")
    output = {}
    prior = None
    for name in DESIGN:
        require(
            digest(ARCHIVE / f"{name}.jsonl.gz") == ARCHIVES[name], "batch identity"
        )
        meta, rows, _ = archived(name, models)
        prior = verify_process(name, meta, rows, receipts[name], prior)
        if local:
            private = run_path("trace-raw-" + name)
            require(
                all(
                    fingerprint(load(private / (key + ".json")))
                    == fingerprint(receipts[name][key])
                    for key in ("launch", "exit")
                )
                and {p.name: digest(p) for p in run_path(name).glob("*.json")}
                == receipts[name]["exit"]["files"],
                "private process or raw JSON mismatch",
            )
        output[name] = rows
    return output


def sources(row):
    return dict(
        zip(
            (o["seq"] for o in row["readings"] if o["reason"] != "cache"),
            row["timings"]["cpu_reader"],
            strict=True,
        )
    )


def placement(rows):
    """All forwards, then the subset supplying the first command of each query."""
    segments = defaultdict(list)
    for r in rows:
        spans = sources(r)
        reads = {x["seq"]: x for x in r["reads"]}
        for span in spans.values():
            key = f"{span['before_class']}:{span['after_class']}"
            match = "same" if span["same_processor"] else "different"
            for group in (key, f"{key}:{match}"):
                segments["all", group].append(span["end"] - span["start"])
        for q in r["queries"]:
            span = spans[reads[q["initial_seq"]]["source"]]
            key = f"{span['before_class']}:{span['after_class']}"
            match = "same" if span["same_processor"] else "different"
            for group in (key, f"{key}:{match}"):
                segments["initial_source", group].append(span["end"] - span["start"])
                if q["first_action"] < q["action_end"]:
                    issue = r["actions"][q["first_action"]]["issue"]
                    segments["first_issue", group].append(issue - q["start"])
    return {
        which: {
            key: latency(xs)
            for (kind, key), xs in sorted(segments.items())
            if which == kind
        }
        for which in ("all", "initial_source", "first_issue")
    }


def outcomes(rows):
    info = report(rows)
    jobs = [j for run in info["runs"].values() for j in run["jobs"]]
    good = [j for j in jobs if j["write_valid"]]
    info["writes"] = {
        "eligible": len(good),
        "authorized": sum(j["result"] == "committed" for j in good),
        "incorrect_commits": sum(
            j["result"] == "committed" and not j["write_valid"] for j in jobs
        ),
        "incorrect_rejections": sum(j["result"] != "committed" for j in good),
        "blocked": sum(j["result"] == "blocked" for j in jobs),
    }
    info["failures"] = [
        {"run": run, "job": i, **j}
        for run, result in info.pop("runs").items()
        for i, j in enumerate(result["jobs"])
        if not j["passed"]
    ]
    del info["pairs"]
    observations = [o for r in rows for o in r["readings"]]
    emitted = [o for o in observations if "published_at" in o]
    info["evidence"] = {
        "predictions": len(observations),
        "cache": sum(o["reason"] == "cache" for o in observations),
        "published": len(emitted),
        "older_at_signal": sum(
            o["generation"] < o["signal_generation"] for o in emitted
        ),
        "discarded": len(observations) - len(emitted),
        "read_from_cache": sum(
            d["seq"] != d["source"] for r in rows for d in r["reads"]
        ),
        "wait": sum(
            c["verdict"] == "wait"
            for r in rows
            for a in r["actions"]
            for c in a["checks"]
        ),
        "receipt_end_present_live": sum(
            t["delivery"]["live_producer_end"]
            for r in rows
            for t in r["transactions"]
            if t["delivery"]
        ),
    }
    info["first_issue_breakdown"] = breakdown(rows)
    info["commits_ms"] = commits(rows)
    info["placement"] = placement(rows)
    return info


def durations(rows):
    """Key physical events by session and task, never by number of producer frames."""
    data = defaultdict(dict)
    for row in rows:
        readings = {o["seq"]: o for o in row["readings"]}
        spans = sources(row)
        for i, tx in enumerate(row["transactions"]):
            k = (row["run"], i, tx["condition"])
            d = tx["delivery"]
            computed = d and "computed" in d
            committed = d and d["result"] == "committed"
            data["receipt_to_consume"][k] = d["start"] - tx["receipt_at"] if d else None
            data["all_consumption"][k] = d["end"] - d["start"] if d else None
            data["worker_compute"][k] = (
                d["computed"] - d["worker_start"] if computed else None
            )
            data["receipt_to_commit"][k] = (
                d["end"] - tx["receipt_at"] if committed else None
            )
            data["committed_consume"][k] = d["end"] - d["start"] if committed else None
            data["validation_and_queue"][k] = (
                d["worker_start"] - d["start"] if committed else None
            )
            data["resume_and_revalidate"][k] = (
                d["end"] - d["worker_end"] if committed else None
            )
        for i, q in enumerate(row["queries"]):
            k = (row["run"], i // 2, i % 2)
            start = q["start"]
            actions = row["actions"][q["first_action"] : q["action_end"]]
            source = readings[readings[q["initial_seq"]]["source"]]
            span = spans[source["seq"]]
            data["initial_source_reader"][k] = span["end"] - span["start"]
            data["initial_source_capture_to_publication"][k] = (
                source["published_at"] - source["source_start"]
            )
            data["initial_query_to_proposal"][k] = (
                row["commands"][q["first_command"]]["end"] - start
            )
            data["initial_query_to_first_issue"][k] = (
                actions[0]["issue"] - start if actions else None
            )
            data["initial_query_to_first_open"][k] = next(
                (a["issue"] - start for a in actions if a["kind"] == "open"), None
            )
            data["initial_query_to_verified_open"][k] = next(
                (
                    c["at"] - start
                    for a in actions
                    if a["kind"] == "open"
                    for c in a["checks"]
                    if c["verdict"] == "accept"
                ),
                None,
            )
    return data


def contrast(a, b):
    require(a.keys() == b.keys() and a, "unpaired event keys")
    differences = []
    cells = Counter()
    for k, x in a.items():
        y = b[k]
        if x is not None and y is not None:
            differences.append(x - y)
        # Missing events do not meet the deadline. Never impute a duration.
        hit_a = x is not None and x < 30
        hit_b = y is not None and y < 30
        cells[hit_a, hit_b] += 1
    return {
        "total": len(a),
        "A": latency(a.values()),
        "B": latency(b.values()),
        "both_measured": len(differences),
        "median_A_minus_B_ms": round(median(differences), 6) if differences else None,
        "under_30_ms": {
            "both": cells[True, True],
            "A_only": cells[True, False],
            "B_only": cells[False, True],
            "neither": cells[False, False],
        },
    }


def pair(a, b):
    require(
        len(a) == len({r["run"] for r in a})
        and [r["schedule"] for r in a] == [r["schedule"] for r in b],
        "unmatched schedules",
    )
    left, right = durations(a), durations(b)
    return {k: contrast(left[k], right[k]) for k in left}


def summarize(records):
    require(list(records) == list(DESIGN), "missing or reordered batches")
    ab, ba = (
        (records["memory08"], records["memory09"]),
        (records["memory11"], records["memory10"]),
    )
    a, b = ab[0] + ba[0], ab[1] + ba[1]
    return {
        "protocol": PROTOCOL,
        "collector": COLLECTOR,
        "archives": ARCHIVES,
        "paired": {"A": outcomes(a), "B": outcomes(b)},
        "contrasts": {"AB": pair(*ab), "BA": pair(*ba), "pooled": pair(a, b)},
        "probe": outcomes(records["memory12"]),
        "sessions": [
            {
                "batch": name,
                "run": r["run"],
                "placement": placement([r]),
                "ms": timing([r]),
            }
            for name, group in records.items()
            for r in group
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Also compare the original private receipts and raw JSON bytes",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Create both reports once, using the original weights",
    )
    parser.add_argument(
        "--weights",
        action="store_true",
        help="Repeat the real gate and policy interventions",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = cpu_models() if args.export or args.weights else None
    records = batches(models, local=args.local)
    selected = {name: group for name, group in records.items() if not DESIGN[name][2]}
    result = summarize(records)
    if args.export:
        require(not STUDY.exists() and not COPIES.exists(), "existing study")
        trials = asyncio.run(perturb(selected, models))
        verify_cases(selected, trials)
        write(COPIES, trials)
    else:
        trials = load(COPIES)
        verify_cases(selected, trials)
        if models is not None:
            repeat = asyncio.run(perturb(selected, models))
            verify_cases(selected, repeat)
            require(
                fingerprint(repeat) == fingerprint(trials),
                "perturbation replay changed",
            )
    result["offline"] = {
        "sha256": digest(COPIES),
        "commits": len(trials),
        "counts": counts(trials),
    }
    if args.export:
        write(STUDY, result)
    require(fingerprint(result) == fingerprint(load(STUDY)), "study changed")
    for key, values in result["contrasts"].items():
        print(key, values["initial_query_to_first_issue"])
    print("Offline only:", result["offline"])


if __name__ == "__main__":
    main()
