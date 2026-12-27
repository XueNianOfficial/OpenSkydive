"""Read both waves, independently verify the original models and apply the page decision."""

import argparse
import gzip
import json

import torch

from ..duplex.device_overlap_audit import typed_equal
from ..online.archive import ARCHIVE, check
from ..online.models import cpu_models
from ..online.publication_study import fingerprint
from ..overlap.disclosure import fields, strict_json
from ..overlap.proof import private
from ..paired.evidence import digest, require, run_path, write
from . import evidence, metrics, plan, reader, reference

RAW = ARCHIVE / "reader-page.jsonl.gz"
REPORT = ARCHIVE / "reader-page.json"
RAW_SHA = "8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7"
REPORT_SHA = "e0e98c745bc10968f9b517bfa8fa7bac4a1f99740b8be029cc6ba9b397067490"
WAVES = {
    1: "72bb618a5f6bc5600597959b57b8647eeed73b53445841024d76c33263faf3ce",
    2: "085b401915be9b6dbceee6207d886d7d1d6741967f8b6aeed9daee451c7d1dac",
}


def validate_header(data):
    fields(data, ("format", "waves"))
    require(
        data["format"] == plan.FORMAT
        and type(data["waves"]) is list
        and len(data["waves"]) == 2,
        "incomplete registered archive",
    )
    earlier = None
    for wave, proof in enumerate(data["waves"], 1):
        evidence.verify_wave(wave, proof, earlier)
        require(fingerprint(proof["complete"]) == WAVES[wave], "altered wave receipt")
        earlier = evidence.stamp(proof["outer"]["end"])


def original_header():
    return {
        "format": plan.FORMAT,
        "waves": [evidence.original_wave(index) for index in WAVES],
    }


def encoded(record):
    return (
        json.dumps(
            record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )


def contents(path):
    with gzip.open(path, "rb") as src:
        data = strict_json(next(src))
        records = {}
        for name in plan.DESIGN:
            item = strict_json(next(src))
            fields(item, ("name", "process", "meta"))
            require(item["name"] == name, "reordered page records")
            rows = [strict_json(next(src)) for _ in range(2)]
            records[name] = (
                item["process"],
                item["meta"],
                rows,
                strict_json(next(src)),
            )
        require(not src.read(1), "extra public records")
    return data, records


def store(path, header, records):
    with (
        path.open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as dest,
    ):
        dest.write(encoded(header))
        for name, (process, meta, rows, ref) in records.items():
            dest.write(encoded({"name": name, "process": process, "meta": meta}))
            for item in (*rows, ref):
                dest.write(encoded(item))


def validate(header, records, *, git=False):
    validate_header(header)
    require(list(records) == list(plan.DESIGN), "incomplete ordered study")
    batches, refs, resources = {}, {}, []
    for index, wave in enumerate(header["waves"], 1):
        previous = evidence.stamp(wave["guard"]["admitted"])
        processes = []
        for name in plan.wave(index):
            process, meta, rows, ref = records[name]
            previous = evidence.verify_batch(name, wave, process, meta, rows, previous)
            if git:
                plan.git_check(evidence.COLLECTOR, meta["manifest"]["sources"])
                git = False
            grid_index = meta["postflight"]["grid_index"]
            for row in rows:
                reader.measured(row, plan.DESIGN[name][-1], grid_index[row["run"]])
                evidence.latest(row)
            # Original consumer, publication lifetime, requests, actions, jobs,
            # ownership, duplicate deliveries, live state and shadow checks.
            batches[name] = (meta, rows, check(meta, rows))
            refs[name] = ref
            processes.append(process)
        resources.append(evidence.load_report(wave, processes))
    return batches, refs, resources


def reference_models():
    plan.cpu_only()
    models = cpu_models()
    require(fingerprint(models.meta) == plan.MODELS, "wrong local CPU checkpoints")
    return models


def replay(records, *, create):
    models = reference_models()
    for name, (process, meta, rows, ref) in records.items():
        folder = run_path(name) / "grids"
        index = meta["postflight"]["grid_index"]
        require(
            {p.name for p in folder.iterdir()}
            == {
                *(k + ".f32" for group in index.values() for k in group),
                *(k + ".json" for k in index),
            }
            and all(private(folder / (k + ".json")) == v for k, v in index.items()),
            "different grid directory or session order",
        )
        actual = reference.generate(name, meta, rows, models)
        if create:
            records[name] = (process, meta, rows, actual)
        else:
            require(typed_equal(ref, actual), "different original-model replay")
        print(name, "full-frame reference checked", flush=True)


def statistics(header, records, *, git=False):
    batches, refs, resources = validate(header, records, git=git)
    matches = reference.summarize(batches, refs, plan.DESIGN)
    equivalent = all(matches[a]["equivalent"] for a in plan.ARMS)
    result = {
        "format": plan.FORMAT,
        "collector": evidence.COLLECTOR,
        "preflight": evidence.PIN,
        "resource_waves": resources,
        "model_checks": matches,
        **metrics.report(batches, equivalent),
    }
    return batches, result


def create_archive(raw_path, report_path):
    require(not raw_path.exists() and not report_path.exists(), "occupied output")
    header = original_header()
    records = {name: (*evidence.original_batch(name), None) for name in plan.DESIGN}
    validate(header, records, git=True)
    replay(records, create=True)
    batches, result = statistics(header, records)
    require(typed_equal(strict_json(encoded(result)), result), "non-JSON statistics")
    store(raw_path, header, records)
    require(digest(raw_path) == RAW_SHA, "different compressed evidence")
    write(report_path, {"archive_sha256": digest(raw_path), **result})
    require(
        typed_equal(
            private(report_path), {"archive_sha256": digest(raw_path), **result}
        ),
        "statistics did not round-trip",
    )
    return batches, result


def study(*, create=False, git=False, local=False):
    if create:
        return create_archive(RAW, REPORT)
    require(
        digest(RAW) == RAW_SHA and digest(REPORT) == REPORT_SHA,
        "changed public study bytes",
    )
    header, records = contents(RAW)
    batches, result = statistics(header, records, git=git)
    require(
        typed_equal(private(REPORT), {"archive_sha256": RAW_SHA, **result}),
        "different public statistics",
    )
    if local:
        require(typed_equal(original_header(), header), "different supervision")
        for name, record in records.items():
            require(
                all(
                    typed_equal(x, y)
                    for x, y in zip(
                        record[:3], evidence.original_batch(name), strict=True
                    )
                ),
                "different original invocation or records",
            )
        replay(records, create=False)
    return batches, result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("create", "git", "local"):
        cli.add_argument("--" + opt, action="store_true")
    torch.set_num_threads(1)
    batches, result = study(**vars(cli.parse_args()))
    print(len(batches), "supervised batches", result["P4_vs_H"]["pooled"])
    print(result["decision"])
    print(digest(RAW), digest(REPORT))
