"""Recompute rstripe01 on public records, with optional local checks of all grids."""

import argparse
import gzip
import json
import re
import subprocess
from hashlib import sha256

import torch

from ..duplex.device_overlap_audit import typed_equal
from ..online.affinity import declaration
from ..online.models import cpu_models
from ..online.publication_study import MODELS, fingerprint, raw_digest
from ..online.reader_plan import git_digests
from ..overlap.disclosure import fields, strict_json
from ..overlap.proof import private
from ..paired import ROOT
from ..paired.evidence import digest, require, write
from ..transient.consumption_archive import stamp
from . import accuracy, design, downstream, run, timing
from .design import ARMS

COLLECTOR = "524b304f7c280fdc55752d7ab47b0dd370c9ba88"
SOURCES = "6a13a02fd293a849e20d19f2b85934be2a173395c41330625c8b34e60ce5cec2"
CONFIG = "551fc34d1ad2f34872c5f11de6e68971fdb77393f5d5a31807fa77a623313eba"
PREFLIGHT = "e0d36811e7a2b1ebea8511b05da0fc972f1dedf4dbc379245b867ebcd3cc39e7"
EXIT_SHA = "54cccfcd114728b055e9f5144a51f93d809b3a25a00ffc8f274b0cf1537b6aa5"
OUTER_SHA = "810cd77c0c0d4fff1a932b18b7059226699206e6e431d40b6fe6355c93df65db"
RAW_SHA = "e507165a43b749eb4e78d129f22fad9b9728849c007b492dc9f2a7cc33bd9916"
REPORT_SHA = "3c201e24b4028905287d8def2b2c4d8fb814449da18184981f5a3acbb520a7da"
FORMAT = "openskydive.reader_stripes.offline.v1"
DIR = ROOT / "research" / "capture"
RAW = DIR / (design.NAME + ".jsonl.gz")
REPORT = DIR / (design.NAME + ".json")
OUTER = ROOT / "artifacts" / "agent2-publication-checks" / "rstripe01-outer"


def git_audit(imports):
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", COLLECTOR, "openskydive"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    files = git_digests(COLLECTOR, [p for p in paths if p.endswith(".py")])
    new = {f"openskydive/stripe_study/{name}.py" for name in run.FILES}
    old = {k: v for k, v in files.items() if k not in new}
    require(
        set(imports) <= files.keys()
        and new <= files.keys()
        and len(old) == 369
        and fingerprint(files) == SOURCES
        and fingerprint(old) == design.BASE_SOURCES
        and design.DOCS
        == git_digests(design.PROTOCOL, design.DOCS)
        == git_digests(COLLECTOR, design.DOCS)
        and git_digests(design.PROTOCOL, old) == old
        and git_digests(
            run.COLLECTOR, [f"openskydive/{n}.py" for n in run.LOCKED]
        ).items()
        <= old.items(),
        "different original source bytes",
    )


def originals():
    folder, logs = run.FOLDER, run.PRIVATE
    require(
        {f.name for f in folder.iterdir()}
        == {"grids", "manifest.json", "pool.json", "calls.jsonl", "complete.json"}
        and {f.name for f in logs.iterdir()}
        == {"console.log", "launch.json", "exit.json"}
        and {f.name for f in OUTER.iterdir()} == {"output.txt", "receipt.json"},
        "original files missing or unexpected",
    )
    m = {"format": FORMAT}
    for kind in ("manifest", "pool", "complete"):
        m[kind] = private(folder / (kind + ".json"))
    m["launch"] = private(logs / "launch.json")
    m["exit"] = private(logs / "exit.json")
    m["outer"] = private(OUTER / "receipt.json")
    require(
        digest(logs / "exit.json") == EXIT_SHA
        and digest(OUTER / "receipt.json") == OUTER_SHA
        and digest(OUTER / "output.txt") == m["outer"]["output"]
        and digest(logs / "console.log") == m["exit"]["console"]
        and digest(logs / "launch.json") == m["exit"]["launch"]
        and {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
        == m["exit"]["files"],
        "original output changed after exit",
    )
    with (folder / "calls.jsonl").open("rb") as f:
        blocks = [strict_json(line) for line in f]
    count = m["complete"]["blocks"]
    final = {k: m["complete"][k] for k in ("grids", "grid_keys", "blocks")}
    log = [
        f"round {r} blocks {design.WARM + (r + 1) * 328}"
        for r in range(-1, design.ROUNDS)
    ]
    require(
        (logs / "console.log").read_text("utf8").splitlines()
        == [*log, design.NAME + " complete " + fingerprint(final)]
        and (OUTER / "output.txt").read_text("utf8").strip()
        == f"verified exit 0 {fingerprint(m['exit']['files'])} {count}",
        "missing progress or termination",
    )
    return m, blocks


def metadata(m, samples, git=False):
    fields(m, ("format", "manifest", "pool", "complete", "launch", "exit", "outer"))
    cfg, pool, completed = m["manifest"], m["pool"], m["complete"]
    launch, receipt, outer = m["launch"], m["exit"], m["outer"]
    fields(launch, ("revision", "pin", "start", "args"))
    fields(receipt, ("status", "end", "revision", "files", "launch", "console"))
    fields(outer, ("start", "end", "status", "output", "screen", "during"))
    fields(
        receipt["files"], ("manifest.json", "pool.json", "calls.jsonl", "complete.json")
    )
    require(
        raw_digest(receipt) == EXIT_SHA
        and raw_digest(outer) == OUTER_SHA
        and raw_digest(launch) == receipt["launch"]
        and receipt["revision"] == launch["revision"] == COLLECTOR
        and typed_equal(outer["status"], 0)
        and typed_equal(receipt["status"], 0)
        and launch["pin"] == PREFLIGHT
        and launch["args"]
        == ["-X", "utf8", "-B", "-m", run.MODULE, "--child", PREFLIGHT]
        and stamp(outer["start"])
        <= stamp(launch["start"])
        < stamp(receipt["end"])
        <= stamp(outer["end"])
        and all(
            raw_digest(m[k]) == receipt["files"][k + ".json"]
            for k in ("manifest", "pool", "complete")
        ),
        "incomplete CPU supervision",
    )
    screen = outer["screen"]
    require(type(screen) is list and 15 <= len(screen) <= 420, "missing launch guard")
    require(
        type(outer["during"]) is list and outer["during"], "missing resource samples"
    )
    for s in screen + outer["during"]:
        accuracy.vector(s, 2)
        require(s[0] > 0 and 0 <= s[1] <= 100, "invalid system load")
    require(
        sum(dt for dt, _ in screen) <= 420.003
        and all(0.9 <= dt <= 1.25 and busy <= 35 for dt, busy in screen[-15:])
        and all(
            any(dt < 0.9 or dt > 1.25 or busy > 35 for dt, busy in screen[i : i + 15])
            for i in range(len(screen) - 15)
        ),
        "launch guard exceeded",
    )
    fields(pool, ("start_ns", "check", "affinity"))
    fields(completed, ("blocks", "grid_keys", "grids", "imports", "cuda_initialized"))
    imports = completed["imports"]
    require(
        m["format"] == FORMAT
        and fingerprint(cfg) == CONFIG
        and cfg["name"] == design.NAME
        and cfg["scope"] == design.SCOPE
        and cfg["sources"] == SOURCES
        and cfg["revision"] == COLLECTOR
        and cfg["models"] == MODELS
        and cfg["cohort"] == fingerprint(samples)
        and cfg["keys"] == design.KEYS
        and cfg["order"] == design.ORDER
        and cfg["protocol"] == design.PROTOCOL
        and cfg["cuda_initialized"] is completed["cuda_initialized"] is False
        and fingerprint({"config": cfg, "check": pool["check"]}) == PREFLIGHT
        and typed_equal(pool["affinity"], declaration("H"))
        and type(pool["start_ns"]) is int
        and pool["start_ns"] > 0
        and type(imports) is list
        and all(
            type(s) is str
            and re.fullmatch(r"openskydive/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+\.py", s)
            for s in imports
        )
        and imports == sorted(set(imports))
        and {f"openskydive/stripe_study/{n}.py" for n in run.FILES} <= set(imports),
        "wrong preflight, configuration or import evidence",
    )
    if git:
        git_audit(imports)


def index(samples, meta, blocks):
    groups = {a: {} for a in ARMS}
    prev = meta["pool"]["start_ns"]
    seen = set()
    output = sha256()
    for (r, key, arms), block in zip(design.schedule(samples), blocks, strict=True):
        fields(block, ("round", "rgb", "calls"))
        require(
            typed_equal(block["round"], r)
            and block["rgb"] == key
            and type(block["calls"]) is list,
            "wrong round or source",
        )
        output.update(
            json.dumps(block, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        )
        for arm, call in zip(arms, block["calls"], strict=True):
            accuracy.check_call(call)
            timing.segments(call)
            require(
                call["arm"] == arm
                and call["times"][0] >= prev
                and (r, key) not in groups[arm],
                "reordered, overlapping or duplicate call",
            )
            groups[arm][r, key] = call
            prev = call["times"][-1]
            seen.add(call["grid"])
    complete = meta["complete"]
    elapsed = stamp(meta["exit"]["end"]) - stamp(meta["launch"]["start"])
    require(
        output.hexdigest() == meta["exit"]["files"]["calls.jsonl"]
        and prev <= elapsed.total_seconds() * 1e9
        and complete["blocks"] == len(blocks) == 1971
        and complete["grids"] == len(seen)
        and complete["grid_keys"] == fingerprint(sorted(seen)),
        "unmatched call bytes, process envelope or grids",
    )
    return groups


def stats(samples, organized, calls, grid_rows, replays):
    checks, impact = accuracy.reader(samples, calls, grid_rows)
    history = accuracy.compare_history(organized, replays)
    equivalent = {
        a: checks[a]["failed_calls"] == 0
        and all(
            not g["changed"] and not g["numeric_failures"] for g in history[a].values()
        )
        for a in ARMS
    }
    measured = {
        a: {k: v for k, v in rows.items() if k[0] >= 0} for a, rows in calls.items()
    }
    warm = {a: {k: v for k, v in rows.items() if k[0] < 0} for a, rows in calls.items()}
    values = {a: timing.times(measured[a]) for a in ARMS}
    contrasts = {
        a: timing.paired(
            samples,
            measured["H"],
            measured[a],
            values["H"]["cycles"],
            values[a]["cycles"],
        )
        for a in ARMS
    }
    return {
        "name": design.NAME,
        "scope": design.SCOPE,
        "collector": COLLECTOR,
        "measurements": values,
        "warmups": {a: timing.times(warm[a]) for a in ARMS},
        "reader_including_warmups": checks,
        "round_zero_diagnostics": impact,
        "history": history,
        "equivalent": equivalent,
        "vs_H": contrasts,
        "selection": timing.select(contrasts, equivalent),
    }


def after(calls, samples, organized):
    run.cpu_only()
    models = cpu_models()
    require(fingerprint(models.meta) == MODELS, "changed downstream weights")
    predictions = {
        arm: {key: downstream.view(calls[arm][0, key]) for key in samples}
        for arm in ARMS
    }
    outputs = accuracy.downstream_outputs(organized, predictions, models)
    run.cpu_only()
    return outputs


def study(*, create=False, local=False, git=False, weights=False):
    if create:
        require(not RAW.exists() and not REPORT.exists(), "archive occupied")
    else:
        require(
            digest(RAW) == RAW_SHA and digest(REPORT) == REPORT_SHA,
            "changed public archive",
        )
    batches, samples = design.records(git=git or create, local=local or create)
    organized = dict(downstream.organize(batches))
    require(len(organized) == 36, "incomplete session history")
    if create:
        meta, blocks = originals()
    else:
        with gzip.open(RAW, "rb") as src:
            meta, grid_rows, replays = (strict_json(next(src)) for _ in range(3))
            blocks = [strict_json(line) for line in src]
    metadata(meta, samples, git=git or create)
    calls = index(samples, meta, blocks)
    if create or local:
        for key, src in samples.items():
            run.frame(key, src)
        actual = accuracy.grids(run.FOLDER / "grids", calls)
        if create:
            grid_rows = actual
        else:
            m, b = originals()
            require(
                typed_equal(grid_rows, actual)
                and typed_equal(m, meta)
                and typed_equal(b, blocks),
                "different local grids or calls",
            )
    if create or weights:
        generated = after(calls, samples, organized)
        if create:
            replays = generated
        else:
            require(typed_equal(replays, generated), "different downstream raw outputs")
    result = stats(samples, organized, calls, grid_rows, replays)
    if create:
        with (
            RAW.open("xb") as out,
            gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
        ):
            for item in (meta, grid_rows, replays, *blocks):
                gz.write(
                    json.dumps(item, allow_nan=False, separators=(",", ":")).encode()
                    + b"\n"
                )
        write(REPORT, {"archive_sha256": digest(RAW), **result})
    require(
        typed_equal(private(REPORT), {"archive_sha256": digest(RAW), **result}),
        "wrong statistics",
    )
    return meta, calls, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("create", "local", "git", "weights"):
        parser.add_argument("--" + option, action="store_true")
    torch.set_num_threads(1)
    meta, calls, report = study(**vars(parser.parse_args()))
    print("blocks", meta["complete"]["blocks"], "grids", meta["complete"]["grids"])
    for a in ARMS:
        print(
            a,
            report["measurements"][a]["stage_ms"]["call"],
            report["equivalent"][a],
            report["vs_H"][a]["failures"],
        )
    print(report["selection"])
    print(digest(RAW), digest(REPORT))
